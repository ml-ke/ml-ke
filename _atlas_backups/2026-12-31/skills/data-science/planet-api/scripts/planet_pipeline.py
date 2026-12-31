#!/usr/bin/env python3
"""Planet API helper: search -> order -> poll -> download (stdlib only).

Examples
--------
  export PL_API_KEY=...
  python3 planet_pipeline.py search --bbox 39.2,-4.75,40.3,-2.85 \
      --start 2025-01-01 --end 2025-04-01 --cloud 0.2 --limit 100 --json-out items.json
  python3 planet_pipeline.py order --items items.json --bundle analytic_8b_udm2 \
      --bbox 39.2,-4.75,40.3,-2.85 --cog --dry-run
  python3 planet_pipeline.py order --items items.json --bundle analytic_8b_udm2 --poll
  python3 planet_pipeline.py download --order-id <id> --out ./scenes

Docs: https://docs.planet.com/develop/apis/
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DATA = "https://api.planet.com/data/v1"
OPS = "https://api.planet.com/compute/ops/orders/v2"
TERMINAL = {"success", "partial", "failed", "cancelled"}


def api_key() -> str:
    key = os.environ.get("PL_API_KEY", "").strip()
    if not key:
        sys.exit("PL_API_KEY is not set (planet.com/account -> My Settings).")
    return key


def _auth_header(auth: str) -> str:
    if auth == "basic":
        # Planet's Data/Basemaps endpoints use HTTP Basic with an empty password.
        return "Basic " + base64.b64encode(f"{api_key()}:".encode()).decode()
    return "api-key " + api_key()


def request(method: str, url: str, body=None, auth: str = "basic",
            retries: int = 4, timeout: int = 180, expect_json: bool = True):
    """HTTP with backoff on 429/5xx. Raises SystemExit with the server's message."""
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "Authorization": _auth_header(auth)}
    delay = 2.0
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw) if (expect_json and raw) else raw
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:800]
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(delay)
                delay *= 2
                continue
            hint = {
                401: "bad or missing API key",
                403: "insufficient quota or missing permission",
                404: "wrong id/path",
                409: "too many active orders (10k cap)",
            }.get(exc.code, "")
            sys.exit(f"HTTP {exc.code} {method} {url}\n{hint}\n{detail}")
        except urllib.error.URLError as exc:
            if attempt < retries:
                time.sleep(delay)
                delay *= 2
                continue
            sys.exit(f"network error: {exc.reason}")
    raise AssertionError("unreachable")


def bbox_to_geojson(bbox: str) -> dict:
    """'w,s,e,n' (lon,lat degrees) -> GeoJSON Polygon in lon/lat order."""
    try:
        w, s, e, n = (float(v) for v in bbox.split(","))
    except ValueError:
        sys.exit("--bbox must be 'west,south,east,north' in degrees")
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        sys.exit("--bbox out of range or inverted (need w<e, s<n)")
    ring = [[w, s], [e, s], [e, n], [w, n], [w, s]]
    return {"type": "Polygon", "coordinates": [ring]}


def build_filter(args, include_asset: bool = True) -> dict:
    config = [{"type": "DateRangeFilter", "field_name": "acquired",
               "config": {"gte": f"{args.start}T00:00:00Z", "lte": f"{args.end}T23:59:59Z"}}]
    if args.cloud is not None:
        config.append({"type": "RangeFilter", "field_name": "cloud_cover",
                       "config": {"lte": args.cloud}})
    if include_asset and args.asset_type:
        config.append({"type": "AssetFilter", "config": [args.asset_type]})
    if args.downloadable:
        config.append({"type": "PermissionFilter", "config": ["assets:download"]})
    return {"type": "AndFilter", "config": config}


def cmd_search(args) -> None:
    body = {"item_types": args.item_type.split(","),
            "filter": build_filter(args, include_asset=bool(args.asset_type))}
    if args.bbox:
        body["geometry"] = bbox_to_geojson(args.bbox)
    url = f"{DATA}/quick-search?{urllib.parse.urlencode({'_page_size': min(args.limit, 250),
                                                         '_sort': 'acquired desc'})}"
    found: list[dict] = []
    seen: set[str] = set()
    while url and len(found) < args.limit:
        page = request("POST", url, body)
        for feat in page.get("features", []):
            props = feat.get("properties", {})
            fid = feat.get("id")
            if not fid or fid in seen:      # guard against overlapping pages
                continue
            seen.add(fid)
            found.append({
                "id": feat.get("id"),
                "item_type": props.get("item_type"),
                "acquired": props.get("acquired"),
                "cloud_cover": props.get("cloud_cover"),
                "clear_percent": props.get("clear_percent"),
            })
            if len(found) >= args.limit:
                break
        url = (page.get("_links") or {}).get("_next")
    print(f"{len(found)} items", file=sys.stderr)
    for it in found[: args.show]:
        print(f"{it['acquired']}  {it['id']}  cloud={it['cloud_cover']:.3f}  {it['item_type']}")
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(found, fh, indent=2)
        print(f"wrote {args.json_out}", file=sys.stderr)


def load_ids(path: str) -> list[str]:
    with open(path) as fh:
        data = json.load(fh)
    ids = []
    for row in data:
        ids.append(row["id"] if isinstance(row, dict) else str(row))
    return ids


def cmd_order(args) -> None:
    ids = load_ids(args.items)
    if not ids:
        sys.exit("no item ids in --items file")
    if len(ids) > 500:
        print(f"WARNING: {len(ids)} items > 500/order cap; split the file.", file=sys.stderr)
    item_type = args.item_type
    if item_type is None:
        with open(args.items) as fh:
            first = json.load(fh)[0]
        item_type = first.get("item_type") if isinstance(first, dict) else None
    if item_type is None:
        sys.exit("--item-type required (items file has no item_type)")

    payload: dict = {
        "name": args.name or f"order-{int(time.time())}",
        "source_type": "scenes",
        "products": [{"item_ids": ids, "item_type": item_type,
                      "product_bundle": args.bundle}],
    }
    tools = []
    if args.bbox:
        tools.append({"clip": {"aoi": bbox_to_geojson(args.bbox)}})
    if args.cog:
        tools.append({"file_format": {"format": "COG"}})
    if tools:
        payload["tools"] = tools
    if args.gcs_bucket:
        if not args.gcs_credentials:
            sys.exit("--gcs-bucket needs --gcs-credentials (path to service-account JSON)")
        with open(args.gcs_credentials, "rb") as fh:
            creds = base64.b64encode(fh.read()).decode()
        payload["delivery"] = {"google_cloud_storage":
                               {"bucket": args.gcs_bucket, "credentials": creds}}

    if args.dry_run:
        shown = json.loads(json.dumps(payload))
        cred = shown.get("delivery", {}).get("google_cloud_storage", {})
        if "credentials" in cred:
            cred["credentials"] = "<redacted base64 service-account json>"
        print(json.dumps(shown, indent=2))
        print(f"\n[dry-run] {len(ids)} items, bundle={args.bundle}, item_type={item_type}",
              file=sys.stderr)
        return

    order = request("POST", OPS, payload, auth="apikey")
    oid = order["id"]
    print(oid)
    if args.poll:
        order = wait_for(oid, timeout_min=args.timeout)
        report(order)
        if args.out and order.get("state") in ("success", "partial"):
            download_results(order, args.out)


def wait_for(order_id: str, timeout_min: int = 90, interval: int = 15) -> dict:
    deadline = time.time() + timeout_min * 60
    while True:
        order = request("GET", f"{OPS}/{order_id}", auth="apikey")
        state = order.get("state")
        print(f"[{state}] {order.get('last_message', '')}", file=sys.stderr)
        if state in TERMINAL:
            return order
        if time.time() > deadline:
            sys.exit(f"timed out after {timeout_min} min; order {order_id} still {state}")
        time.sleep(interval)


def report(order: dict) -> None:
    print(f"order {order['id']} -> {order['state']}", file=sys.stderr)
    if order.get("error_hints"):
        print(f"error_hints: {order['error_hints']}", file=sys.stderr)
    for res in order.get("results", []):
        print(f"  {res.get('delivery')}  {res.get('name')}", file=sys.stderr)


def download_results(order: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for res in order.get("results", []):
        if res.get("delivery") != "success" or not res.get("location"):
            continue
        dest = os.path.join(out_dir, res.get("name") or os.path.basename(
            urllib.parse.urlparse(res["location"]).path))
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        # Pre-signed URL: no Authorization header, and it expires.
        with urllib.request.urlopen(res["location"], timeout=600) as src, open(dest, "wb") as fh:
            while chunk := src.read(1 << 20):
                fh.write(chunk)
        print(f"downloaded {dest}", file=sys.stderr)


def cmd_download(args) -> None:
    order = request("GET", f"{OPS}/{args.order_id}", auth="apikey")
    if order.get("state") not in TERMINAL:
        order = wait_for(args.order_id, timeout_min=args.timeout)
    report(order)
    download_results(order, args.out)


def cmd_stats(args) -> None:
    body = {"item_types": args.item_type.split(","), "interval": args.interval,
            "filter": build_filter(args, include_asset=bool(args.asset_type))}
    data = request("POST", f"{DATA}/stats", body)
    buckets = data.get("buckets", [])
    total = sum(b.get("count", 0) for b in buckets)
    for b in buckets:
        print(f"{b.get('start_time', '?')[:10]}  {b.get('count', 0)}")
    print(f"total: {total}", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description="Planet API: search, order, download.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--item-type", default="PSScene")
        sp.add_argument("--start", required=True, help="YYYY-MM-DD")
        sp.add_argument("--end", required=True, help="YYYY-MM-DD")
        sp.add_argument("--cloud", type=float, help="max cloud cover fraction 0-1")
        sp.add_argument("--bbox", help="west,south,east,north in degrees")
        sp.add_argument("--asset-type", help="e.g. ortho_analytic_8b")
        sp.add_argument("--downloadable", action="store_true",
                        help="add PermissionFilter assets:download")

    s = sub.add_parser("search", help="query the catalog")
    common(s)
    s.add_argument("--limit", type=int, default=50)
    s.add_argument("--show", type=int, default=10)
    s.add_argument("--json-out")
    s.set_defaults(func=cmd_search)

    t = sub.add_parser("stats", help="free scene-count histogram (quota planning)")
    common(t)
    t.add_argument("--interval", default="month", choices=["hour", "day", "week", "month", "year"])
    t.set_defaults(func=cmd_stats)

    o = sub.add_parser("order", help="create an order from an items file")
    o.add_argument("--items", required=True, help="JSON from `search --json-out`")
    o.add_argument("--item-type")
    o.add_argument("--bundle", required=True)
    o.add_argument("--name")
    o.add_argument("--bbox", help="clip AOI west,south,east,north")
    o.add_argument("--cog", action="store_true", help="file_format COG")
    o.add_argument("--gcs-bucket")
    o.add_argument("--gcs-credentials", help="service-account JSON path")
    o.add_argument("--poll", action="store_true")
    o.add_argument("--out", help="download into this dir when --poll succeeds")
    o.add_argument("--dry-run", action="store_true", help="print payload, spend nothing")
    o.add_argument("--timeout", type=int, default=90, help="poll timeout in minutes")
    o.set_defaults(func=cmd_order)

    d = sub.add_parser("download", help="download a finished order")
    d.add_argument("--order-id", required=True)
    d.add_argument("--out", default="./planet_downloads")
    d.add_argument("--timeout", type=int, default=90)
    d.set_defaults(func=cmd_download)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
