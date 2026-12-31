---
name: google-earth-engine
description: "Earth Engine: auth, composites, zonal stats, exports."
version: 1.0.0
author: Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [remote-sensing, satellite-imagery, earth-engine, gee, geospatial, ndvi]
    related_skills: [planet-api, jupyter-live-kernel]
---

# Google Earth Engine (Python)

## Overview

Earth Engine (EE) is a petabyte catalog plus a parallel compute service. You do not
download scenes: you describe a computation in Python/JavaScript, EE evaluates it
server-side over the whole archive, and you either pull a small result to the client
(`getInfo`) or export a raster/table to Drive, Cloud Storage or an EE asset.

Two clients hit the same backend: the **Python API** (`ee`, `pip install
earthengine-api`) and the **JavaScript API** (Code Editor). Recipes transfer 1:1
except for syntax; the `ui` module is JavaScript-only — in Python use `geemap`.

Docs: https://developers.google.com/earth-engine/guides (guides), `/apidocs`
(reference), `/datasets` (catalog with copy-paste ids).

## When to Use

- Free Sentinel-1/2, Landsat, MODIS, DEM, Dynamic World, JRC water at any scale.
- Per-polygon statistics over long time series without storing rasters.
- Cloud-masked composites, NDVI/NDBI indices, change detection, simple
  classification (random forest, CART) with training data.
- Reproducible global analyses: the script *is* the dataset.

**Don't use this for:** commercial very-high-resolution imagery (Planet — see
`planet-api`), sub-2 m individual-tree detection (needs Maxar/Planet/NICFI), or
heavy custom deep learning (EE hosts inference over TF SavedModels, but train
elsewhere).

## 1. Install, authenticate, initialize

```bash
pip install earthengine-api --upgrade     # conda: conda update -c conda-forge earthengine-api
earthengine authenticate                  # CLI equivalent of ee.Authenticate()
```

```python
import ee
ee.Authenticate()                          # once per machine; writes ~/.config/earthengine/credentials
ee.Initialize(project="my-ee-project")     # every session
print(ee.String("hello from EE").getInfo())
```

Rules:
- **A Cloud project is mandatory.** It must be registered for Earth Engine and have
  the EE API enabled. "EE API has not been used in project X" = wrong/missing
  `project=` or API not enabled.
- `ee.Authenticate()` auto-picks an auth mode: `colab` → `notebook` (other Jupyter)
  → `localhost` (browser, no gcloud) → `gcloud`. Override with
  `ee.Authenticate(auth_mode="notebook")` when the default fails; `force=True`
  re-mints credentials (also the fix for "missing required scopes").
- Remote/headless box: `earthengine authenticate --auth_mode=notebook` and paste the
  code, or install gcloud and use `auth_mode="gcloud"`.
- Unattended jobs: Application Default Credentials
  (`google.auth.default()` then `ee.Initialize(creds, project=...)`) or a service
  account key. Never commit the JSON key.
- `earthengine set_project my-project` persists the default project for the CLI;
  `--project` overrides per call. `ee.Initialize` uses the same default.

## 2. Client vs server — the one concept that causes most bugs

Everything you build (`ee.Image`, `ee.Number`, `ee.FeatureCollection`) is a
**server-side handle**. Printing it shows the request graph, not data.

- `.getInfo()` pulls a value to Python and **blocks**; large/expensive requests
  error or hang. Use only for small scalars (counts, one dict of stats).
- Never loop `getInfo()` over hundreds of features — use `reduceRegions` (one call)
  or `Export.table`.
- Python client-side numbers and `ee.Number` do not mix: wrap with `ee.Number(x)`,
  and inside `.map()` use `lambda img: ...` (single expression) or a def.
- Expensive results belong in an **export task**, not in `getInfo()`.

```python
# wrong: 256 round-trips
for f in fc.toList(256).getInfo(): ...
# right: one server-side reduction
stats = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=30)
```

## 3. Core objects cheat sheet

| Object | Build it | Useful methods |
|---|---|---|
| `ee.Image` | `ee.Image("COPERNICUS/S2_SR_HARMONIZED/…")` | `select`, `normalizedDifference`, `clip`, `updateMask`, `reduceRegion`, `sampleRegions`, `set` |
| `ee.ImageCollection` | `ee.ImageCollection(id)` | `filterBounds`, `filterDate`, `filter`, `map`, `median`, `mosaic`, `first`, `size`, `aggregate_array`, `linkCollection` |
| `ee.Geometry` | `ee.Geometry(geojson)`, `.Rectangle`, `.Point`, `.Polygon` | `bounds`, `buffer`, `area`, `centroid`, `intersects` |
| `ee.FeatureCollection` | `ee.FeatureCollection(id)` | `filter`, `map`, `reduceRegions`, `merge`, `sort`, `size`, `first` |
| `ee.Filter` | `ee.Filter.eq/lt/gt/and/or/dateRange/bounds` | compose with `ee.Filter.and(*filters)` |
| `ee.Reducer` | `.mean() .median() .sum() .count() .minMax() .percentile([10,90])` | `.forEach`, `.combine`, `.group` |
| `ee.Date` | `ee.Date("2025-01-01")` | `advance`, `format`, `millis` |

Datasets worth memorising: `COPERNICUS/S2_SR_HARMONIZED` (S2 L2A, 10/20/60 m),
`COPERNICUS/S2_HARMONIZED` (L1C), `LANDSAT/LC08/C02/T1_L2` and `LC09` (30 m SR),
`COPERNICUS/S1_GRD` (SAR), `GOOGLE/DYNAMICWORLD/V1` (10 m land cover),
`JRC/GSW1_4/GlobalSurfaceWater`, `MODIS/061/MOD13Q1` (250 m NDVI/EVI),
`USGS/SRTMGL1_003` (30 m DEM). Confirm every id on the catalog page — ids drift.

## 4. Recipe: cloud-masked Sentinel-2 composite (Cloud Score+)

`COPERNICUS/S2_SR_HARMONIZED` carries a coarse `SCL`/`QA60` mask; **Cloud Score+**
is the modern per-pixel quality band and works on L1C or L2A.

```python
import ee
ee.Initialize(project="my-ee-project")

aoi   = ee.Geometry.Rectangle([39.20, -4.75, 40.30, -2.85])   # [w,s,e,n] lon/lat
s2    = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
csp   = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
QA, CLEAR = "cs_cdf", 0.60          # 0.50–0.65 usually works; higher = stricter

def mask_cs(img):
    return img.updateMask(img.select(QA).gte(CLEAR))

composite = (s2.filterBounds(aoi)
               .filterDate("2025-01-01", "2025-04-01")
               .linkCollection(csp, [QA])       # attaches cs/cs_cdf to each S2 image
               .map(mask_cs)
               .median()
               .clip(aoi))
ndvi = composite.normalizedDifference(["B8", "B4"]).rename("NDVI")
```

Notes: `linkCollection(collection, ["cs_cdf"])` requires the property/band name list;
`cs` is a raw score, `cs_cdf` is a calibrated percentile — prefer `cs_cdf`. Verify
Cloud Score+ actually covers your date range (it is a derived product and can lag);
fall back to the `SCL` mask if it does not.

## 5. Recipe: zonal statistics

```python
stats = ndvi.reduceRegions(
    collection=sites,             # ee.FeatureCollection with a geometry per row
    reducer=ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True),
    scale=30,                     # ALWAYS set scale; default 1 degree is useless
    maxPixels=1e9,
    tileScale=4,                  # >1 if you hit "computation timed out"
)
rows = stats.getInfo()["features"]      # small result — keep the AOI/count small
```

`reduceRegion` (single image, single region) works the same way. Weighted reducers
count a pixel if ≥ ~1/256 of it intersects the region; that quantisation is why tiny
AOIs at coarse `scale` return `null` — drop `scale`, not `maxPixels`.

## 6. Exports and batch tasks

```python
task = ee.batch.Export.image.toCloudStorage(
    image=ndvi.toFloat(), description="kaya_ndvi_2025q1",
    bucket="my-bucket", fileNamePrefix="kaya/ndvi_2025q1",
    region=aoi, scale=10, crs="EPSG:32737",
    maxPixels=1e13, fileFormat="GeoTIFF",
)
task.start()
print(task.status())        # {'state': 'READY'|'RUNNING'|'COMPLETED'|'FAILED', 'id': …}
```

- `toDrive(image, description, folder, fileNamePrefix, region, scale, crs)` for
  ad-hoc pulls; `toAsset(image, description, assetId, …)` for server-side products.
  `toAsset` errors above 1e8 pixels unless you raise `maxPixels`.
- Always set `region` + `scale` (or `crsTransform`) on image exports — otherwise you
  export the union of everything upstream at 1 km.
- Tasks are asynchronous and survive the session. `earthengine task list`,
  `earthengine task info <id>`, `earthengine task cancel <id>`.
- Prefer COG output (`fileFormat="GeoTIFF"` + consume with GDAL/rasterio) or
  `toAsset` when downstream is EE itself.

## 7. Uploads / own data

```bash
earthengine upload image --asset_id=projects/my-project/assets/myscene gs://bucket/img.tif
earthengine upload table --asset_id=projects/my-project/assets/sites gs://bucket/sites.shp
earthengine upload external_image --manifest manifest.json      # register a COG in place
earthengine acl set public projects/my-project/assets/myscene
```
`external_image` (COG-backed asset) avoids copying big rasters into EE — the manifest
points at `gs://` URIs plus `startTime`/`endTime`. Upload sources must already be in
Cloud Storage; EE cannot read your local disk.

## 8. Quotas, tiers, cost control

- Noncommercial projects default to the **Community Tier**; paid/commercial plans
  raise concurrency and egress. Heavy jobs fail with quota errors that look like
  code bugs — check the quotas page before rewriting the script.
- Concurrent batch exports are capped per project; `earthengine alpha project_config
  get|set --max_concurrent_exports=N` inspects/limits it.
- Cost drivers: `getInfo()` on big objects, exporting unclipped collections, and
  `scale=1` over large AOIs. Clip/filter early (`.filterBounds` first, `.clip` last
  before export).
- `tileScale=2..8` fixes most "computation timed out" / "too many concurrent
  aggregations" errors without changing results.

## Common Pitfalls

1. **Forgetting `ee.Initialize(project=…)`** → "EE API has not been used in project".
2. **`filterDate` needs an end date** and is exclusive at the end:
   `filterDate("2025-01-01","2025-04-01")` = Jan+Feb+Mar.
3. **Band names differ by collection**: S2 SR/Harmonized use `B8`,`B4`,`B11`,`B12`
   (and `SCL`); Landsat C02 L2 uses `SR_B4`,`SR_B5`,`ST_B10`; S1 uses `VV`,`VH`.
   `normalizedDifference` needs exactly two existing bands.
4. **`scale` omitted in `reduceRegion`** silently reduces at 1 degree.
5. **`.getInfo()` on a collection of hundreds** — split into `reduceRegions` or an
   export; otherwise timeouts and quota burn.
6. **Python `ui` module does not exist** — use `geemap`/`folium` for maps.
7. **`ee.Number` vs Python float**: `img.multiply(2)` is fine, but
   `img.multiply(x)` with a Python float inside `.map()` often is; comparisons need
   `ee.Number`. When in doubt wrap.
8. **NDVI on L2A is already surface reflectance** (scaled by 10000 in the raw band
   values, but `normalizedDifference` cancels the scale — no manual /10000 needed).
9. **Assets are immutable**: to change metadata use `earthengine asset set`; to
   replace pixels, re-upload to a new id and copy.
10. **JS examples don't paste into Python** — `function`→`lambda`/`def`,
    `//`→`#`, `and`→`.And`, `{}`→kwargs dict.

## Verification Checklist

- [ ] `ee.Initialize` succeeds and `ee.Number(1).getInfo()` returns `1`
- [ ] `collection.size().getInfo()` > 0 for the AOI/date window (catches bad
      geometry order, wrong dates, collection id typos)
- [ ] Composite band list and projection checked (`image.projection().getInfo()`)
- [ ] Zonal stats use an explicit `scale` and a `maxPixels`/`tileScale` strategy
- [ ] Export task reaches `COMPLETED`; output opens in GDAL with expected CRS/bands
- [ ] No credentials, project ids or service-account keys committed

## One-Shot Recipe

```bash
pip install earthengine-api geemap
earthengine authenticate
python3 scripts/gee_s2_export.py --project my-ee-project \
  --bbox 39.20,-4.75,40.30,-2.85 --start 2025-01-01 --end 2025-04-01 \
  --stats --export gcs --bucket my-bucket --scale 10 --dry-run
```
Drop `--dry-run` to create the task; the script prints the task id and polls state.
See `references/recipes.md` for classification, time-series trends, joins, and
`references/errors-and-quotas.md` for the error catalogue.
