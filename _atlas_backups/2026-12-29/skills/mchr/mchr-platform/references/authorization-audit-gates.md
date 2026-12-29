# Authorization gating audit — MCHR API

Gate: `verifyPatientAccess(patientId, ctx.user)` in `packages/api/src/trpc.ts`.
- admin → allowed, writes an `ADMIN_RECORD_ACCESS` row to `audit_trail`, returns `{}`
- patient → only when `user.id === patientId`
- clinician → account active (`isAccountActive`, 15 s cache; `invalidateAccountStatus` after admin changes) AND `accessGrants` row with `status = 'Active'` AND `expiresAt > now`; writes `CLINICIAN_RECORD_VIEW` to `access_logs`
- `isAuthenticated` middleware rejects suspended clinician/admin tokens on the next request (independent of JWT TTL)

Pending grants are deduped in `consent.requestAccess` (reuses the live row and rotates the OTP) and the 3-requests-per-5-minutes limit is enforced there; migration `0007` adds the partial unique index `uq_access_grants_pending_pair` on `(patient_id, clinician_id) WHERE status='Pending'`, and `requestAccess` catches the `23505` race by rotating the winner's row — any new insert path must reuse that find-or-rotate logic. `adminProcedure` chains `isAuthenticated` before `isAdmin` so a suspended admin is locked out on the next request too (it used to skip the active-account check).

## Patterns applied across routers (copy these for new endpoints)

- **Ownership binding**: after `verifyPatientAccess(patientId)`, confirm the `pregnancyId`/`childId` belongs to that patient before querying/inserting (`assertPregnancyOwned`, `assertChildOwned` in `visits.ts`/`children.ts`). An id from the client is never trusted on its own.
- **Grant-scoped lists**: clinician lists (appointments, queue, patients directory, insights) derive `patientIds` from the clinician's Active unexpired `access_grants` and return `[]` when there are none — never fall back to a global query. Admin uses `admin.*` procedures.
- **Role-gated writes**: clinical writes (ANC/PNC/delivery, growth, immunization, preventive-care status, appointment check-in/status) assert `clinician|admin`; patients can only act on their own appointments (`status: 'Cancelled'`) and own demographics.
- **Field minimisation**: clinicians see only `{id, fullName, phone, nationalId, dob, bloodGroup, rhesus}` for granted patients; appointment patient relations select columns explicitly; `rawOtp` is never selected outside the owning patient's `patientPendingRequests`.
- **Never ship `passwordHash`**: Drizzle relational queries (`db.query.x.findFirst/findMany`, and `with:` relations like `patient: true` / `clinician: true`) return **every** column, including `password_hash`. Pass `columns: { passwordHash: false }` on the root and on each user relation, or destructure the hash out before returning (`patients.get/update`, `appointments.getById`, `admin.listClinicians/listPatients/listAccessLogs/listHospitals`, `clinicians.me` already do this). Add a regression check that `"passwordHash" in response === false`.
- **Identity masking pre-consent**: `consent.requestAccess` returns `maskName` + `maskPhone` until the grant is Active; `patients.search` returns only `{ id, fullName (masked), phone (masked) }` (exact phone/nationalId, min 4 chars) — no DOB/nationalId echo.

## Gap sites that recur — verify each

1. Alias/getter endpoints that take a `childId` or other id instead of `patientId` and skip the gate (fixed examples: `children.getGrowthRecords`, `children.getImmunizations`, `visits.getAntenatalVisits` now require `patientId` + ownership binding).
2. List endpoints with an **optional** `patientId`: trace the no-input branch (`appointments.list` scopes to grants; `todayQueue` returns an empty queue instead of a global fallback).
3. Patient-owner paths allowed by `verifyPatientAccess` that should be clinician-only.
4. Clinician UI calling `adminProcedure` procedures → FORBIDDEN at runtime (fixed via `audit.myActivity`, `insights.clinicianSummary`).
5. `patients.list` for clinicians returns granted patients with minimal columns; directory lookup by identifier goes through `consent.requestAccess`.
6. Status drift: `access_grants.status` stays `'Active'` after `expiresAt` passes — queries enforce `expiresAt > now`; UI computes expiry itself (history derives `Expired`).
7. Fake enrichment: procedures returning placeholder joins or seeding rows when a table is empty (both fixed: `listAuditLogs` resolves actor names; `listSupportTickets` never seeds).
8. `ai.chat` must derive `audience` from `ctx.user.role` (patients only get the patient assistant).

## Transition / concurrency guards (apply to every stateful grant or booking)

- Read-then-write on a status column is a race. Every consent transition is `db.update(accessGrants).set({...}).where(and(eq(id), <allowed status predicate>[, gt(expiresAt, now)])) .returning()` and the handler throws when 0 rows come back (`BAD_REQUEST`/`CONFLICT`). Activation MUST predicate `status='Pending' AND expires_at > now()` so a decline/revoke/suspend racing between the read and the write cannot be revived to Active, and two concurrent correct OTP submissions cannot both activate and double-notify.
- OTP attempt counter: `set({ attemptCount: sql\`${accessGrants.attemptCount} + 1\` })` with `status='Pending'`, branch on the returned row, and revoke the grant immediately when the returned count reaches `MAX_OTP_ATTEMPTS` (the old code read-then-wrote `count + 1`, which parallel guesses defeated, and only revoked on the 6th call).
- Resend/rotation and the `23505` fallback update must predicate `status='Pending'` (plus `gt(expiresAt, now)` for the resend); on 0 rows re-read — Active → return `ALREADY_ACTIVE`, else throw `CONFLICT`. Without the predicate a resend writes `raw_otp` back onto an Active/terminal grant and overwrites the 2-hour expiry with the 10-minute pending TTL.
- cancel/decline predicate `status='Pending'`; revoke predicates `inArray(status, ["Active","Pending"])`; admin revoke always sets `Revoked` (never `Declined`) and notifies the patient too.
- Read-side expiry: `patientPendingRequests` / `myPendingRequests` run `expireStalePendingGrants` (scoped UPDATE `Pending + expires_at <= now` → `Expired`, `raw_otp NULL`, `logAccess`, `logMutation`) before selecting; otherwise an abandoned Pending OTP lives at rest until someone retries the pair.
- `admin.toggleClinicianStatus` is idempotent (return early if already in target state), runs the status update + live-grant revocation in one `db.transaction`, predicates the grant revocation on `inArray(status, ["Active","Pending"])`, and returns a row without `passwordHash`.
- **Reason-bearing FORBIDDEN copy is machine-parsed**: when no Active grant exists, `verifyPatientAccess` reads the caller's latest grant for that (patient, clinician) pair and throws `Consent was revoked…` / `Consent has expired…` / `Patient consent required…` so clinician `classifyConsentError` matches the `revoked`/`expired` substrings and renders a precise recovery panel. Every variant must keep the word `consent` — the integration test asserts `/consent/i` on the revoked path. Changing this copy ⇒ update the test regex in the same commit.
- `requestAccess` returns `maxAttempts`; the 5th failed `grantAccess` throws `TOO_MANY_REQUESTS` after the grant is already `Revoked` with `raw_otp` cleared. Client contract: validate `/^\d{6}$/` before submitting (a 4–5 digit code must not burn an attempt) and reset the pending block when the error code is `TOO_MANY_REQUESTS`.

## Other leak / integrity sites fixed (re-check on new endpoints)

- `patients.list` admin branch, `admin.toggleClinicianStatus` raw `.returning()`, `admin.listAccessLogs` nested `grant` (exposes `raw_otp` + `otp_hash`), `admin.listHospitals` nested `clinicians.clinician`: all need `columns: { passwordHash: false }` / explicit grant column allowlist. Never spread a returned clinician/patient row.
- `patients.update` rejects `bloodGroup`, `rhesus`, `hivStatus` for role `patient` (clinical provenance); the patient edit modal no longer submits them.
- `hospitals.create` / `admin.createHospital`: `created_by_clinician_id` FK → `clinicians(id)`, so an admin actor must pass `undefined`/null there (attribute via `audit_trail`, `changedBy: ctx.user.id`).
- `ai.chat` accepts only `role: z.enum(["user","assistant"])` and `ai.service` filters out any other role before building `fullMessages` — no client-injected system turn over the maternal-health safety prompt.
- Admin bulk PHI reads (`admin.listPatients`, `listClinicians`, `listAccessLogs`) write an `ADMIN_RECORD_ACCESS` row (use `ctx.user.id` as `recordId`, not a sentinel UUID); `getSystemTelemetry`'s `activeAppointmentsToday` / `auditEventsLast24h` are scoped counts (EAT day / 24 h), not lifetime totals.
- `preventiveCare.create` must verify `input.childId` belongs to `input.patientId` before insert (`db.query.children.findFirst({ where: and(eq(children.id, childId), eq(children.patientId, patientId)) })`).
- `appointments.update`: empty `updateData` → return `current` (Drizzle rejects `.set({})` with a 500); capture `{ grantId }` from `verifyPatientAccess` and `logAccess({ grantId, action: "UPDATE_APPOINTMENT" })`; actor-aware clinician notification copy; patient self-cancel gets a confirmation notification.
- `appointments.todayQueue` excludes `Cancelled`/`No-Show` via `notInArray`; `checkIn` refuses `Completed`/`Cancelled`/`No-Show` and skips the notification when already `Arrived`.

## Fast check

```bash
grep -n "protectedProcedure" packages/api/src/routers/*.ts          # every procedure
# then confirm each has verifyPatientAccess(...) or an explicit role check
grep -n "patientId: z.string().optional()" packages/api/src/routers/*.ts   # trace the no-input branch
```
