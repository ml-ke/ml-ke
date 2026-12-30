---
name: planet-api
description: "Planet API: search, order, download satellite imagery."
version: 1.0.0
author: Hermes Agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [remote-sensing, satellite-imagery, planet, orders-api, data-api, geospatial]
    related_skills: [google-earth-engine, jupyter-live-kernel]
---

# Planet APIs (Planet Insights Platform)

## Overview

Planet sells commercial optical imagery: **PlanetScope** (PSScene, ~3 m daily),
**SkySat** (~0.5 m tasking), **Pelican** (~0.5 m), **Tanager** (hyperspectral), plus
**Mosaics/Basemaps** (monthly global COG mosaics). Access is programmatic through a
family of REST APIs under `api.planet.com`, all keyed off one account.

Four APIs carry ~95% of real work:

| Need | API | Endpoint root |
|---|---|---|
| Find scenes by AOI/date/cloud | Data API (search) | `https://api.planet.com/data/v1` |
| Fetch a known list of scenes to disk/cloud | Orders API v2 | `https://api.planet.com/compute/ops/orders/v2` |
| Continuous delivery of everything matching a filter | Subscriptions API | `https://api.planet.com/subscriptions/v1` |
| Browse/download Mosaics, stream tiles | Basemaps + Tiles | `https://api.planet.com/basemaps/v1` |
| Stats without downloading (Sentinel-2/Landsat too) | Statistical API | `https://services.sentinel-hub.com/statistics/v1` |

Docs: https://docs.planet.com/develop/apis/ — every page has a "Copy for LLM" /
`<page>.md` twin (e.g. `https://docs.planet.com/develop/apis/orders.md`). Fetch the
`.md` version, not the rendered HTML, when you need to re-check something.

## When to Use

- User has (or asks about) a Planet subscription/API key and wants PlanetScope,
  SkySat, Pelican or Tanager imagery.
- Task needs imagery newer than Sentinel-2's 5-day cadence at ~3 m — PlanetScope is
  daily; Sentinel-2 via Earth Engine is not.
- Monthly seamless basemaps (deforestation, urban extent, change baselines).
- You must compute per-AOI statistics over Sentinel-2/Landsat without downloading
  rasters (Statistical API).

**Don't use this for** free medium-resolution global time series (use Earth Engine /
`google-earth-engine`), Sentinel-1 SAR mosaics (use Earth Engine or a STAC catalog),
or per-pixel analytics you can do server-side on public data. Planet is
**commercial**: every download consumes quota, and quota exhaustion returns `403`.

## 0. Decision: Planet vs Earth Engine vs STAC

| Want | Use |
|---|---|
| Free S2/Landsat/S1, petabyte-scale compute, exports | Earth Engine |
| Daily ~3 m, 8-band, per-scene delivery, mosaics | Planet |
| Bulk COG access from AWS with no account | STAC (Element84 Earth Search) |
| Per-polygon vegetation index statistics, no raster download | Planet Statistical API |

## 1. Authentication

Three mechanisms. Pick one per script and set it once in the environment.

```bash
export PL_API_KEY='<key from planet.com/account → My Settings>'
```

| Mechanism | How | Notes |
|---|---|---|
| **API key, HTTP Basic** | `curl -u "$PL_API_KEY:"` | Data, Basemaps, Tiles endpoints. Empty password is required. |
| **API key, header** | `-H "Authorization: api-key $PL_API_KEY"` | Accepted by Orders/Subscriptions examples. |
| **OAuth2 client credentials (M2M)** | token from `https://services.sentinel-hub.com/auth/realms/main`, `scope=planet` | Preferred for unattended automation; **required** on `services.sentinel-hub.com`. API keys never work there. |

Rules that bite:
- API keys grant **the owner's full platform rights** — treat as a password; never
  commit them, never put them in a URL that gets logged (except the documented WMTS
  `?api_key=` tile URL, which is the one place a query-string key is expected).
- Planet intends to deprecate API keys; new automation should use OAuth2 M2M.
- OAuth2 tokens are JWTs and expire. Refresh on expiry, **not** per request — the
  auth service throttles clients that re-auth in a loop.

## 2. Data API — search the catalog

### Quick search (one-off)

```bash
curl -sS -X POST "https://api.planet.com/data/v1/quick-search?_page_size=50&_sort=acquired%20desc" \
  -u "$PL_API_KEY:" -H "Content-Type: application/json" -d '{
    "item_types": ["PSScene"],
    "geometry": {"type":"Polygon","coordinates":[[[39.20,-4.75],[40.30,-4.75],[40.30,-2.85],[39.20,-2.85],[39.20,-4.75]]]},
    "filter": {"type":"AndFilter","config":[
      {"type":"DateRangeFilter","field_name":"acquired","config":{"gte":"2025-01-01T00:00:00Z","lte":"2025-03-01T00:00:00Z"}},
      {"type":"RangeFilter","field_name":"cloud_cover","config":{"lte":0.20}},
      {"type":"AssetFilter","config":["ortho_analytic_8b"]},
      {"type":"PermissionFilter","config":["assets:download"]}
    ]}
  }'
```

- `geometry` is GeoJSON in **lon,lat** order (EPSG:4326) — the classic silent bug.
- Pagination is `_links._next`; follow the link, never construct page URLs.
- Quick search results stay queryable for 30 days.

### Saved search (recurring)

```bash
curl -sS -X POST https://api.planet.com/data/v1/searches -u "$PL_API_KEY:" \
  -H "Content-Type: application/json" \
  -d '{"name":"kaya-quarterly","search_type":"saved","item_types":["PSScene"],"filter":{...}}'
# then: GET /data/v1/searches/{search_id}/results   |   list: GET /data/v1/searches/?search_type=saved
```

### Filter grammar

Field filters: `DateRangeFilter` (gte/gt/lt/lte on `acquired`, `published`),
`RangeFilter` (numeric: `cloud_cover`, `view_angle`, `sun_elevation`),
`NumberInFilter`, `StringInFilter` (`quality_category`, `instrument`,
`ground_control`), `GeometryFilter`, `AssetFilter`, `PermissionFilter`,
`UpdateFilter`. Logical: `AndFilter`, `OrFilter`, `NotFilter` wrapping `config`
arrays. Full grammar: `references/reference.md`.

### Catalog stats (scene-count planning before ordering)

```bash
curl -sS -X POST https://api.planet.com/data/v1/stats -u "$PL_API_KEY:" \
  -H "Content-Type: application/json" \
  -d '{"item_types":["PSScene"],"interval":"month","filter":{...}}'
```
`interval` ∈ `hour|day|week|month|year`. Run this **before** an order to estimate
quota spend — it is free.

### Items and assets

```bash
curl -sS -u "$PL_API_KEY:" https://api.planet.com/data/v1/item-types/                     # what you can search
curl -sS -u "$PL_API_KEY:" https://api.planet.com/data/v1/item-types/PSScene/items/<ITEM_ID>
curl -sS -u "$PL_API_KEY:" https://api.planet.com/data/v1/item-types/PSScene/items/<ITEM_ID>/assets
```

Each asset entry carries `_links.activate`. Activation is asynchronous (minutes):
`POST` to that href, then poll the asset list until `status == "active"`, then read
`location` and download. Prefer Orders for anything bulk — single-asset activation
is rate-limited to **2 req/s** and one-at-a-time.

## 3. Orders API v2 — deliver scenes

```bash
curl -sS -X POST https://api.planet.com/compute/ops/orders/v2 \
  -H "Authorization: api-key $PL_API_KEY" -H "Content-Type: application/json" -d '{
  "name": "kaya-2025-q1",
  "source_type": "scenes",
  "products": [{"item_ids":["20250101_081234_12_2401"],"item_type":"PSScene","product_bundle":"analytic_8b_udm2"}],
  "tools": [{"clip":{"aoi":{"type":"Polygon","coordinates":[[[39.20,-4.75],[40.30,-4.75],[40.30,-2.85],[39.20,-2.85],[39.20,-4.75]]]}}},
            {"file_format":{"format":"COG"}}],
  "delivery": {"google_cloud_storage": {"bucket":"my-bucket","credentials":"<base64 service-account json>"}}
}'
```

**The service contract** — `name`, `source_type` (`scenes`|`basemaps`), `products`
are required. Optional: `tools`, `delivery`, `hosting`, `notifications`. Omit
`delivery` and you get expiring signed URLs instead ("direct download").

**States** (poll `GET /compute/ops/orders/v2/{id}`): `queued` → `running` →
`success` | `partial` | `failed` | `cancelled`. Only `queued` orders are
cancellable (`PUT {id}`). `error_hints` explains failures but is not a stable
contract — log it, don't branch on its text.

**Limits:** 500 items/order (50 for `SkySatCollect`/`TanagerScene`/`PelicanScene`
with zip delivery; ≤100 `SkySatCollect` with the file_format tool); 10 000 active
orders/org (queued+running) before `409`; 3 req/s to create. Fewer, fatter orders
run faster per asset than many small ones.

**Bundles are item-type specific** — do not guess. `PSScene` bundles:
`analytic_3b_udm2`, `analytic_8b_sr_udm2`, `analytic_8b_udm2`, `analytic_sr_udm2`,
`analytic_udm2`, `basic_analytic_8b_udm2`, `basic_analytic_udm2`, `visual`.
Authoritative JSON: `https://api.planet.com/compute/ops/bundles/spec`;
tool↔item-type compatibility: `.../compute/ops/compatibility/spec`.

**Download:** each `results[].location` is a pre-signed URL — no auth needed, but it
**expires** (`expires_at`). Re-`GET` the order to mint fresh links. Use
`file_format: {"format":"COG"}` whenever the consumer is GDAL/rasterio/rioxarray.

**Cancelling:** `PUT {id}` (queued only) or bulk `POST /compute/ops/bulk/orders/v2/cancel`
with `{}` (all queued) or `{"order_ids":[…]}`.

## 4. Subscriptions API — continuous delivery

For "every new scene matching X, forever, into my bucket". Same filter grammar as
the Data API, plus `delivery` and `source`. `POST /subscriptions/v1`,
`PUT|PATCH /subscriptions/v1/{id}`, bulk `POST /subscriptions/v1/bulk`. Forwardfill
is prioritised over backfill. Use this instead of cron+Orders for monitoring.

## 5. Basemaps + Tiles

```bash
curl -sS -u "$PL_API_KEY:" "https://api.planet.com/basemaps/v1/series/"
curl -sS -u "$PL_API_KEY:" "https://api.planet.com/basemaps/v1/mosaics/?name__is=global_monthly_2025_01_mosaic"
curl -sS -u "$PL_API_KEY:" "https://api.planet.com/basemaps/v1/mosaics/$MOSAIC_ID/quads/?bbox=39.2,-4.75,40.3,-2.85"
curl -sS "https://api.planet.com/basemaps/v1/mosaics/$MOSAIC_ID/wmts?api_key=$PL_API_KEY"   # GetCapabilities
```
Quads are COGs on a fixed grid; each quad entry has a direct download link.
Basemaps rate limits are generous (100 req/s quads, 600 req/s other), so
parallelise quad fetches — unlike the Data API.

## 6. Analysis APIs on `services.sentinel-hub.com`

Processing / Statistical / Batch Statistical / BYOC live on the Sentinel Hub domain
and accept **only OAuth2** — no API keys. Statistical API needs an evalscript whose
`evaluatePixel()` **must** return a `dataMask` output (it defines excluded pixels);
default `sampleType` is `FLOAT32`. Supports `aggregationInterval` (`P10D`),
`percentiles.k`, and histogram binning. Two deployments: EU
`services.sentinel-hub.com` and US `services-uswest2.sentinel-hub.com` — data
sources must be in the same deployment.

## 7. SDK and CLI (preferred over raw curl for real work)

```bash
pip install -U planet        # v3; also installs the `planet` CLI
planet auth login            # OAuth2 authorization-code flow (recommended)
planet --help
planet data search --item-type PSScene --bbox 39.2,-4.75,40.3,-2.85 ...
planet orders create order.json
planet orders download <order-id>
```

Python (v3 API — note `Planet()` not `planet.api.ClientV1`):
```python
from planet import Planet, data_filter
from planet.order_request import build_request, product, clip_tool

pl = Planet()                      # picks up stored credentials
f = data_filter.and_filter([
    data_filter.date_range_filter("acquired", gte="2025-01-01T00:00:00Z"),
    data_filter.range_filter("cloud_cover", lte=0.2),
])
for item in pl.data.search(["PSScene"], search_filter=f, limit=100):
    print(item["id"])
```
The SDK also ships `planetlabs/planet-mcp` (experimental MCP server) if the harness
speaks MCP. See `references/sdk-and-cli.md`.

## Common Pitfalls

1. **Geometry order.** Planet wants GeoJSON `[lon, lat]`. Reversing silently returns
   zero scenes or a wildly wrong AOI.
2. **Basic auth needs the empty password.** `-u "$PL_API_KEY:"` — the trailing colon
   is not optional.
3. **Order download links expire.** Long jobs re-`GET` the order before downloading.
4. **`partial` is not `failed`.** Missing assets usually mean an unentitled asset
   type; check `_permissions` on the item before ordering.
5. **403 on create** = insufficient quota, not bad auth. Verify with `/data/v1/stats`
   (free) and the Reports API.
6. **5 MB POST body cap.** Large `item_ids` lists must be split into several orders.
7. **`quality_category` is a string** (`standard`, `preview`) — filter with
   `StringInFilter`, not `RangeFilter`.
8. **Don't hand-roll `_next` URLs.** They carry opaque tokens.
9. **Scene-level `cloud_cover` is over the whole scene.** For a small AOI use the
   `/coverage` endpoint (`mode=UDM2`) before spending quota.
10. **Rate limits are per API key**: activation 2 rps, download 5, search 5, other 10.
    Back off on 429; do not parallel-hammer.

## Verification Checklist

- [ ] `PL_API_KEY` set; a `GET /data/v1/item-types/` returns 200
- [ ] Search returns non-zero items for the AOI (sanity-check bbox lon/lat order)
- [ ] Bundle name appears in `/compute/ops/bundles/spec` for that item type
- [ ] Order reaches `success` (not `partial`) and every `results[].delivery == "success"`
- [ ] Downloaded file opens in GDAL/rasterio; CRS and band count as expected
- [ ] No API key committed to git or pasted into a shared log

## One-Shot Recipes

**scenes → COGs on disk, with quota pre-check**
```bash
python3 scripts/planet_pipeline.py search --bbox 39.2,-4.75,40.3,-2.85 \
  --start 2025-01-01 --end 2025-03-01 --cloud 0.2 --item-type PSScene --limit 50 --json-out items.json
python3 scripts/planet_pipeline.py order --items items.json --bundle analytic_8b_udm2 \
  --bbox 39.2,-4.75,40.3,-2.85 --cog --poll --out ./scenes
```
`--dry-run` prints the exact order payload without spending quota — use it first.
