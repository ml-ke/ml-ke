# Planet SDK v3 (`planet`) and CLI

Source: https://planet-sdk-for-python.readthedocs.io/en/stable/ (v3 is current;
`pip install -U planet`, Python ≥ 3.10). SDK + CLI cover Data, Orders and
Subscriptions.

## Auth

```bash
pip install -U planet
planet auth login        # OAuth2 authorization-code flow; token cached in ~/.planet
```

`Planet()` picks the stored session up automatically. For CI/unattended runs prefer
an OAuth2 client-credentials env or a service token; do not ship an interactive
session file. API keys still work where the underlying endpoint accepts them.

## Python

```python
from planet import Planet, data_filter
from planet.order_request import (
    build_request, product, clip_tool, google_cloud_storage, file_format_tool,
)

pl = Planet()

# --- search -----------------------------------------------------------------
f = data_filter.and_filter([
    data_filter.date_range_filter(field_name="acquired",
                                  gte="2025-01-01T00:00:00Z", lte="2025-04-01T00:00:00Z"),
    data_filter.range_filter(field_name="cloud_cover", lte=0.2),
    data_filter.geometry_filter(geom=aoi_geojson),
    data_filter.asset_filter(asset_types=["ortho_analytic_8b"]),
    data_filter.permission_filter(),
])
items = list(pl.data.search(["PSScene"], search_filter=f, limit=100))
ids = [i["id"] for i in items]

# --- order ------------------------------------------------------------------
req = build_request(
    name="kaya-q1",
    products=[product(item_ids=ids, item_type="PSScene",
                      product_bundle="analytic_8b_udm2")],
    tools=[clip_tool(aoi_geojson), file_format_tool("COG")],
    delivery=google_cloud_storage(bucket="my-bucket", credentials=b64_sa_json),
)
order = pl.orders.create_order(req)
order = pl.orders.wait(order["id"])          # blocks until terminal state
paths = pl.orders.download_order(order["id"], directory="./scenes")

# --- assets -----------------------------------------------------------------
meta = pl.data.get_item("PSScene", ids[0])          # or list_item_assets(...)
assets = pl.data.list_item_assets("PSScene", ids[0])
```

Other useful entry points: `pl.orders.get_order`, `pl.orders.list_orders`,
`pl.orders.cancel_order`, `pl.orders.cancel_orders([ids])`,
`pl.orders.aggregated_order_stats()`, `pl.data.get_item_coverage(item_type, id, geom)`.

## CLI

```bash
planet --help
planet orders request --item-type PSScene --bundle analytic_8b_udm2 \
    --name 'kaya-q1' --clip "$GEOJSON" --delivery "$DELIVERY" \
    ID1,ID2 | planet orders create -
planet orders list --state success --created-on ../2025-01-01T00:00:00Z
planet orders get  $ORDER_ID
planet orders download $ORDER_ID
planet orders cancel $ORDER_ID
planet subscriptions request-catalog ...   # build a subscription body
planet subscriptions request-source  ...
```

`planet orders request` emits a JSON body on stdout; piping it into
`planet orders create -` is the documented pattern for building complex orders
without hand-writing JSON.

## Planet MCP

`planetlabs/planet-mcp` (experimental) wraps the SDK as a local MCP server — useful
where the agent runtime speaks MCP instead of shelling out (`native-mcp` skill).

## Version traps

- v1/v2 clients exposed `planet.api.ClientV1`, `Auth`, and `planet auth init`
  (API-key retrieval). All removed/changed in v3 — old blog snippets will not run.
- v3 has both a sync client (`planet.Planet`) and an asyncio client; don't mix
  examples from the two guides.
