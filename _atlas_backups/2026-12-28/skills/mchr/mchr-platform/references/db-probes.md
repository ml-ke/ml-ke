# DB probes, env and migrations (MCHR)

No `psql` on this host. Connect with the Neon serverless driver from **inside `packages/db`** so Node resolves `@neondatabase/serverless` and the workspace deps.

## Probe recipe

1. Write a temp dot-file in `packages/db` (delete it afterwards):

```js
// packages/db/.dbcheck.mjs
import { config } from 'dotenv';
config({ path: '../../.env' });
import { neon } from '@neondatabase/serverless';
const sql = neon(process.env.DATABASE_URL);
const r = await sql`select current_database() as db,
  (select count(*) from patients)::int as patients,
  (select count(*) from clinicians)::int as clinicians,
  (select count(*) from access_grants)::int as grants`;
console.log(JSON.stringify(r[0]));
process.exit(0);
```

2. `cd packages/db && timeout 40 node .dbcheck.mjs; rm -f .dbcheck.mjs`

Pitfalls:
- A script outside the package (or in `/tmp`) fails `ERR_MODULE_NOT_FOUND` — resolve deps from `packages/db`.
- Heredoc writes to `/tmp` can fail with "Disk quota exceeded"; use write_file inside the repo or the scratch dir.
- The neon fetch occasionally throws a transient `fetch failed` / `ETIMEDOUT` on IPv6; run the probe with `NODE_OPTIONS='--dns-result-order=ipv4first'` and retry once before investigating (the repo's `db/src/index.ts` and `migrate.ts` already force ipv4first).
- The legacy literal column `"50"` on `notifications` was renamed to `type` by migration `0004`; if you land on an older branch that still shows `"50"` in `information_schema`, quote it in any raw column list.
- Read env keys without printing values: `grep -E '^[A-Z_]+=' .env | sort` — `DATABASE_URL` (pooled runtime), `DIRECT_URL` (migrations), `STAGING_*`, `PROD_*`, `ENCRYPTION_KEY`, `MISTRAL_API_KEY`, `APP_ENV`.

## Schema & migrations

- Schema files: `packages/db/src/schema/{users,records,consent,system}.ts`, barrel `index.ts`.
- Migrations: `packages/db/drizzle/NNNN_*.sql` + `meta/_journal.json`; the Drizzle migrator reads the journal + SQL only (snapshots are for `generate`).
- **An applied migration is immutable.** The migrator skips every journal entry whose `when` is not greater than the last applied timestamp, so editing an already-applied `.sql` file has zero effect. To change something an applied migration did, add the next sequential `NNNN_*.sql` and a new journal entry `{idx, version:"7", when: <higher ms>, tag, breakpoints:true}` — hand-written idempotent SQL works (`DO $$ ... IF NOT EXISTS ... $$`, `ADD COLUMN IF NOT EXISTS`, `CREATE INDEX IF NOT EXISTS`); you do not need `db:generate`.
- Hand-written migrations are safe to test immediately: `pnpm --filter @mchr/db db:migrate` applies pending journal entries against `DIRECT_URL || DATABASE_URL` and prints `Neon migrations applied successfully!`.
- Schema edits do not reach the API's TypeScript types until `pnpm --filter @mchr/db build` (the API resolves `@mchr/db` via `dist/`).
- `pnpm --filter @mchr/db db:generate` then `pnpm --filter @mchr/db db:migrate` (uses `DIRECT_URL || DATABASE_URL`; `--prod` uses `PROD_DIRECT_URL/PROD_DATABASE_URL`). Neon HTTP driver is selected when the URL contains `neon.tech`.
- `pnpm run seed` truncates and repopulates (wipe order is listed in `packages/db/src/seed.ts`). The default `pnpm --filter @mchr/db seed` run **preserves existing rows** (`SAFEGUARD: Existing data detected...`); pass `-- --reset` (or `--force`) to wipe and re-apply changed seeded identifiers — do this after editing seed phones/personas, then update `docs/testing/01-test-accounts-and-access.md` to match.

## Test-DB gating (why `DATABASE_URL` is not a gate)

- `packages/db/src/index.ts` runs `dotenv.config()` on the repo `.env` at import time. Any test module that imports `@mchr/db` (directly or via `appRouter`) therefore sees `process.env.DATABASE_URL` set even when the shell did not export it — `describe.skipIf(!process.env.DATABASE_URL)` never skips locally, and `pnpm test` silently mutates the dev Neon branch. Gate mutating integration tests on an explicit opt-in flag the `.env` does not define: `const hasDb = process.env.MCHR_RUN_DB_TESTS === "1" && Boolean(process.env.DATABASE_URL);` and run `MCHR_RUN_DB_TESTS=1 pnpm --filter @mchr/api test` when you want them. Keep pure unit tests (masking, formatting) in a separate always-run file.
- Integration tests share module-global rate-limit buckets (in-memory `Map`) and seeded data: use a distinct seeded clinician per test (main flow Amani, rate limit Geoffrey, IDOR Faith), clean any live Pending grant for the pair before calling `requestAccess`, and keep each test within the 3-per-5-min quota.

## Drizzle snapshot gap

- `meta/` snapshots exist only through `0003`; `0004`–`0007` are hand-written SQL registered in `_journal.json`. `pnpm --filter @mchr/db db:generate` is interactive at the `notifications."50" → type` rename prompt (answer with down-arrow + Enter to pick "rename"), needs `NODE_OPTIONS='--import tsx'` to load the `.js`-suffixed schema imports, and diffs against the stale `0003` snapshot — running it on the current tree will emit duplicate/invalid DDL. Do not run `db:generate`/`db:push` on a DB that already has `0004`–`0007`; extend the note in `docs/database.md` instead. Keep schema indexes declared (`idx_notifications_user_unread`, `idx_access_grants_clinician_status`, partial unique `uq_access_grants_pending_pair`) so a future generate does not drop them.
