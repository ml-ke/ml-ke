# Earth Engine errors, quotas, limits

Grouped by the failure text you actually see. Most "code bugs" are one of these.

## Authentication / project

| Error | Cause | Fix |
|---|---|---|
| `EEException: Please authorize access to your Earth Engine account` | no credentials | `ee.Authenticate()` |
| `Earth Engine API has not been used in project X before or it is disabled` | `project=` missing/wrong, or API not enabled | pass the right `ee.Initialize(project=...)`; enable the EE API in Cloud Console |
| `Project has an incompatible OAuth2 Client configuration` | notebook auth project already has an OAuth client | use another project for auth, or `auth_mode="gcloud"`/`"localhost"` |
| `redirect_uri_mismatch` | remote box with no browser | `ee.Authenticate(quiet=True)` + gcloud, or `auth_mode="notebook"` |
| `...requires a quota project, which is not set` | ADC without quota project | `earthengine set_project MY_PROJECT` or `gcloud auth application-default set-quota-project MY_PROJECT` |
| `Missing required scopes for [Cloud Storage / BigQuery]` | creds minted without cloud-platform scope | `ee.Authenticate(force=True)` |
| `earthengine: command not found` | CLI installed in a venv not on PATH | activate the venv, or use `python -m ee.cli`-style invocation from that env |

## Compute limits

| Error | Cause | Fix |
|---|---|---|
| `User memory limit exceeded` | one tile's computation too big | `tileScale=4..8`, smaller `scale`, smaller AOI, or export instead of `getInfo` |
| `Computation timed out` | long server computation | `tileScale`, split the AOI/time range, export to asset |
| `Image.reduceRegion: Too many pixels in the region. Found N, but only 10000000 allowed` | default `maxPixels` | raise `maxPixels`, coarsen `scale`, or `bestEffort=True` |
| `Too many concurrent aggregations` | many parallel reductions in one graph | `tileScale`, or fold them into one `reduceRegions` |
| `Collection query aborted after accumulating over 5000 elements` | `toList(...)`/`getInfo` over a big collection | use reducers (`aggregate_array`, `reduceColumns`) instead of client-side loops |
| `Image.export: maxPixels exceeded` (toAsset) | >1e8 px default | set `maxPixels` explicitly, or export tiles |
| Export task `FAILED` with no clear message | usually region/scale/CRS mismatch or permissions on the bucket | set `region`+`scale`+`crs` explicitly; verify bucket write for the EE service account |
| `Array: No band named ...` / `Image.select: Pattern ... did not match` | band names differ per collection | print `image.bandNames().getInfo()` before selecting |

## Quotas and tiers

- Noncommercial projects run on the **Community Tier** by default; paid plans raise
  concurrent batch tasks and request throughput. Tier is changeable per project.
- Batch tasks have a per-project concurrency cap; excess tasks queue (state `READY`)
  and can sit there for hours. `earthengine alpha project_config get` shows
  `maxConcurrentExports`.
- Interactive (`getInfo`) and batch quotas are separate — a script that works
  interactively can still queue forever in batch.
- Cloud Storage egress and Drive quota are billed/limited outside EE.

## Practical cost rules

1. Filter first (`.filterBounds`, `.filterDate`, `.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))`),
   `clip` last (clipping early prevents EE from using the collection's own tiling).
2. Composite before reducing: `collection.median().reduceRegions(...)` is one pass;
   `collection.map(reduceRegions)` is N passes.
3. `bestEffort=True` is a silent accuracy loss — prefer an explicit coarser `scale`
   so you know what resolution you reported.
4. Export floats as `Float32`/`Int16` (`toFloat()`, `.byte()`, `.int16()`), not
   `Float64`; it halves output size.
5. Delete intermediates (`earthengine rm`) and cancel abandoned tasks; assets count
   against storage quota.

## Reproducibility

- Pin the script, the collection ids **and** the `ee.Initialize` project in the
  write-up; EE datasets get reprocessed and ids get version suffixes.
- Record `image.get("system:time_start")` ranges and `collection.size()` in outputs.
- Prefer exporting to an EE asset or a versioned bucket path over Drive folders.
