# Planet API reference extract

Verified against https://docs.planet.com/develop/apis/ (fetched 2026-12). Every page
has a `.md` twin: append `.md` to the page path, or use the "Copy for LLM" button.

## Endpoint map

| API | Method + path |
|---|---|
| Data: item types | `GET /data/v1/item-types/` , `GET /data/v1/item-types/{item_type}` |
| Data: quick search | `POST /data/v1/quick-search` (`?_page_size=`, `?_sort=acquired asc\|desc`) |
| Data: saved search | `POST /data/v1/searches` , `GET /data/v1/searches/` , `GET /data/v1/searches/{id}/results` |
| Data: stats | `POST /data/v1/stats` |
| Data: item | `GET /data/v1/item-types/{it}/items/{id}` |
| Data: assets | `GET /data/v1/item-types/{it}/items/{id}/assets` |
| Data: activate asset | `POST` the asset's `_links.activate` href |
| Data: AOI clear coverage | `POST /data/v1/item-types/{it}/items/{id}/coverage?mode=UDM2&band=…` |
| Orders: create/list | `POST|GET /compute/ops/orders/v2` |
| Orders: get/cancel | `GET|PUT /compute/ops/orders/v2/{id}` |
| Orders: bulk cancel | `POST /compute/ops/bulk/orders/v2/cancel` |
| Orders: stats | `GET /compute/ops/stats/orders/v2` |
| Orders: bundle spec | `GET /compute/ops/bundles/spec` |
| Orders: tool compat matrix | `GET /compute/ops/compatibility/spec` (`?by=tools`, `?by=item-types`) |
| Subscriptions | `POST /subscriptions/v1` , `PUT|PATCH /subscriptions/v1/{id}` , `POST /subscriptions/v1/bulk` |
| Basemaps | `GET /basemaps/v1/series/` , `/basemaps/v1/mosaics/` , `/basemaps/v1/mosaics/{id}/quads/?bbox=lx,ly,ux,uy` , `/basemaps/v1/mosaics/{id}/wmts?api_key=` |
| Features (saved AOIs) | `GET|POST /pl/features/my/{collection_id}/…` then reference as `{"type":"ref","content":"pl:features/my/{c}/{f}"}` |
| Destinations (saved cloud creds) | `/destinations/v1/…` |
| Catalog API | metadata-only search across collections |
| Reports | usage/download/tasking reports for billing reconciliation |

## Item types

`PSScene` (PlanetScope, 3–8 band, ~3 m, daily) · `SkySatScene` · `SkySatCollect`
(ortho composite) · `SkySatVideo` (FMV) · `PelicanScene` (~0.5 m) ·
`TanagerScene` / `TanagerMethane` (hyperspectral) · `REOrthoTile` / `REScene`
(RapidEye legacy).

## Filter grammar

Body shape: `{"item_types":[…], "filter":{…}, "geometry":{GeoJSON or ref}}`.

```json
{"type":"AndFilter","config":[
  {"type":"DateRangeFilter","field_name":"acquired","config":{"gte":"2025-01-01T00:00:00Z","lte":"2025-04-01T00:00:00Z"}},
  {"type":"RangeFilter","field_name":"cloud_cover","config":{"lte":0.2}},
  {"type":"StringInFilter","field_name":"quality_category","config":["standard"]},
  {"type":"AssetFilter","config":["ortho_analytic_8b"]},
  {"type":"PermissionFilter","config":["assets:download"]}
]}
```

| Filter | Config | Typical fields |
|---|---|---|
| `DateRangeFilter` | `gte`,`gt`,`lt`,`lte` | `acquired`, `published`, `updated` |
| `RangeFilter` | `gte`,`gt`,`lt`,`lte` | `cloud_cover`, `view_angle`, `sun_elevation`, `clear_percent` |
| `NumberInFilter` | array of numbers | `gsd` |
| `StringInFilter` | array of strings (bools ok) | `quality_category`, `instrument`, `ground_control`, `satellite_id` |
| `GeometryFilter` | GeoJSON geometry | footprint intersects |
| `AssetFilter` | array of asset types | "has published asset X" |
| `PermissionFilter` | `["assets:download"]` or `["tasked"]` | entitlement scoping |
| `UpdateFilter` | `gt`,`gte` date | republished/improved items since date (post 2020-04-10 items) |
| `AndFilter`/`OrFilter`/`NotFilter` | array of filters | logical composition |

Gotchas: `quality_category` is a **string**; `cloud_cover` is a **fraction 0–1**;
nesting `assets:download` inside `OrFilter`/`NotFilter` does not behave as "any
downloadable item" — keep it in an `AndFilter`.

## Order body

```json
{
  "name": "string, required",
  "source_type": "scenes | basemaps",
  "products": [
    {"item_ids": ["…"], "item_type": "PSScene", "product_bundle": "analytic_8b_udm2"}
    /* mosaics: {"mosaic_name": "…", "geometry": {GeoJSON}} or {"quad_ids": ["1050-1374"]} */
  ],
  "tools": [{"clip": {"aoi": {…}}}, {"file_format": {"format": "COG"}}],
  "delivery": {"google_cloud_storage": {"bucket": "…", "credentials": "<b64 json>"}
              /* amazon_s3: {"bucket","aws_access_key_id","aws_secret_access_key","region"} */
              /* azure_blob_storage: {…} */},
  "hosting": {"sentinel_hub": {}},
  "notifications": {"email": true, "webhook": {"url": "https://…"}}
}
```

Tools (scenes): band math, clip, composite, coregister, file_format, harmonize,
reproject, tile, TOAR. Tools (mosaics): band math, clip, merge, reproject.
`clip.aoi` accepts a GeoJSON Polygon/MultiPolygon (≤1500 vertices per ring, min
1 m²) **or** a Features API ref. `file_format.format` includes `COG`, `GTIFF`,
`PL_NITF` and friends.

Delivery layout: assets land under `<order-name>/<item_type>/<item_id>/<asset>`.
`hosting: {"sentinel_hub": {}}` imports into Sentinel Hub instead of a bucket.

## Order states

| state | meaning |
|---|---|
| `queued` | accepted, cancellable |
| `running` | processing/delivering; not cancellable |
| `success` | all requested data delivered |
| `partial` | finished, some items missing (availability/permission) — check `error_hints` |
| `failed` | failed; see `error_hints` |
| `cancelled` | cancelled |

## Errors

`4xx` = request problem; `5xx` = Planet-side. `403` on order create = insufficient
quota. `409` on create = 10 000 active-order ceiling. `429` = rate limit — back off
exponentially, per key.

## Rate limits (per API key)

Data API: activation 2 r/s, download 5 r/s, search 5 r/s, other 10 r/s.
Orders: create/list/get 3 r/s, download 5 r/s, spec 10 r/s, bulk cancel 5 r/s.
Basemaps: quads 100 r/s, other 600 r/s.
Max POST body: 5 MB.
