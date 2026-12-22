# Portal UX / PWA hygiene checklist (MCHR)

Topical depth for the three Next.js portals (`patient-web` 3001, `clinician-web` 3002, `admin-web` 3003). The always-on rules live in `SKILL.md`; this file is the recipe set for the defects the council review keeps finding.

## Patient PWA (`apps/patient-web`)

- **Service worker must not cache API responses.** `public/sw.js` used `caches.match(req) || fetch(req)` for every GET, which cached `/trpc/*` query URLs (@trpc v10 uses GET for queries with the Authorization header) — consent OTPs, notifications and decrypted patient records survived sign-out and were served across accounts on a shared phone. Rules: return early for `pathname.startsWith("/trpc")`, `"/api"`, or any request with `authorization`; cache-first only for `/_next/static/*`; network-first with cache/`/offline` fallback for navigations; bump `CACHE_NAME` (`mchr-patient-v2`) on changes.
- `lib/session.ts` `clearSession()` must clear tokens, `BOOTED_KEY`, AND delete all Cache Storage keys (`caches.keys() -> caches.delete`).
- `viewport` in `app/layout.tsx`: no `maximumScale`/`userScalable: false` (WCAG 1.4.4 pinch-zoom).
- Persona chips + default test password: wrap the WHOLE block in `{showTestHint && (...)}` where `showTestHint = process.env.NODE_ENV !== "production"`. Patient chips use National IDs; clinician chips use seeded emails (see `packages/db/src/seed.ts`). A prod build must not list patient national IDs or clinician emails.
- Dates: `apps/patient-web/src/lib/format.ts` exports `localeFor(lang)` (`sw-KE` / `en-GB`), `formatDate`, `formatDateTime`, `formatBloodGroup`. Grep for `"en-GB"` and local `function formatDate` copies before shipping — the Swahili-first UI must not show English month/weekday names.
- Edit profile: blood group / Rh / HIV status are clinical fields; the patient role cannot write them (`patients.update` returns FORBIDDEN). Show blood group read-only via `formatBloodGroup` (signed `A+` wins; legacy `bloodGroup "A" + rhesus "Positive"` renders as `A+`, never `A+ Positive`).
- Consent page: 1-second ticker only runs when there is at least one pending/active grant; pending/active queries poll 5 s, history 30 s, `refetchIntervalInBackground: false`; revoke/decline callbacks invalidate the consent queries AND `notifications.unreadCount/list` (the patient receives a self-notification).
- High-risk heuristics: `bloodGroup === "O"` never matches stored `O+`/`O-` — normalise (`trim().toUpperCase()`, `startsWith("O")` + `rhesus === "Negative" || endsWith("-")`).
- Offline page copy must not promise cached records unless a real offline cache exists (the SW now only caches the shell).

## Clinician portal (`apps/clinician-web`)

- **Grant-loss lock**: `PatientDetailClient` watches `consent.activeQueue` (10 s poll); on had-grant → no-grant it sets `grantLost`, invalidates `patients.get`, `visits.getActivePregnancy`, `children.list`, `preventiveCare.list` and renders `ConsentRequiredPanel`. `ChildHealthClient` / `RapidVisitEntryClient` do not poll `activeQueue` yet — add the same watcher before claiming a record is locked.
- Maternal vs child milestones: `preventiveCare.list({ patientId })` returns mother's FANC/IPTp/TT `${careType}` rows AND every linked child's KEPI rows. Filter `maternalMilestones = milestones.filter((m) => !m.childId)` before `completed / total`, `slice(0,5)` and care strips (overview `app/page.tsx` and `PatientDetailClient`).
- Consent request / pending / OTP flows exist in three places (`app/patients/page.tsx` request tab, its pending list, `components/consent-required.tsx`): validate `/^\d{6}$/` client-side, use `pending.maxAttempts` (server `MAX_OTP_ATTEMPTS`), show attempts-left, invalidate the same set (`consent.activeQueue`, `myPendingRequests`, `patients.list`, `appointments.todayQueue`, `insights.clinicianSummary`, `notifications.unreadCount`), and prefer a shared component next time it is touched.
- Visit entry: include `iptpDose` (select 1–5) in `visits.createAntenatalVisit` payload and invalidate `preventiveCare.list`; otherwise the IPTp milestone never completes (acceptance scenario X-02).
- Queue: backend `todayQueue` excludes `Cancelled`/`No-Show`; `nextUp` must pick from waiting/checked/progress, not any non-completed row.
- Delivery/PNC: send an explicit `hospitalId` (facility select defaults to the grant's facility name match) — never `hospitals[0]`; the delivery form must require birth weight + gender for a live birth.
- `t(en, sw)` only. `trpc.useUtils()` everywhere (not deprecated `useContext`). Greeting derives from `new Date().getHours()`; sidebar links carry `aria-current="page"`.
- Request-access CTAs should deep-link `/patients?tab=request` once the page reads `?tab=`; bare `/patients` opens the "With access" tab.

## Admin portal (`apps/admin-web`)

- `providers.tsx` needs the same QueryCache/MutationCache `UNAUTHORIZED` handler as the other portals (clear `mchr_admin_token`/`mchr_admin_id`, redirect `/login`); the tRPC client must not fall back to `mchr_clinician_token`.
- Tab state: read `?tab=` on mount and keep it in sync on change; notifications link to `/?tab=support` / `/?tab=clinicians`.
- Clinician approve/suspend dialog requires a reason for BOTH actions (`min 3` chars, enforced API-side too); status = Active / Pending approval (`approvedAt == null`) / Suspended (`approvedAt` set).
- Audit trail and access logs: async feedback uses role=alert/status; access-log filters (`action`, `fromDate`, `toDate`) map to `admin.listAccessLogs` input; header actions hidden on `/login`.

## Verification (live)

- Start API + portals, drive tRPC over HTTP from Python (`POST /trpc/<proc>` with `Authorization: Bearer`) for cross-portal steps, and use the browser for UI checks. Native `window.confirm()` blocks CDP `Runtime.evaluate` — use in-page dialogs.
- Patient-web build table: every route < 150 kB First Load JS; `RichMarkdownRenderer` / `MamaAIChat` lazy-loaded via `next/dynamic({ ssr: false })`.
