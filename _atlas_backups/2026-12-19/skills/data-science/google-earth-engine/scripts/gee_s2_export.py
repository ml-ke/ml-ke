#!/usr/bin/env python3
"""Sentinel-2 NDVI composite -> zonal stats and/or batch export (Earth Engine).

Examples
--------
  # inspect the plan without touching Earth Engine
  python3 gee_s2_export.py --project my-ee --bbox 39.20,-4.75,40.30,-2.85 \
      --start 2025-01-01 --end 2025-04-01 --dry-run

  # real run: stats to stdout, COG to Cloud Storage, poll the task
  python3 gee_s2_export.py --project my-ee --bbox 39.20,-4.75,40.30,-2.85 \
      --start 2025-01-01 --end 2025-04-01 --stats --export gcs \
      --bucket my-bucket --scale 10 --poll

Requires: pip install earthengine-api ; then `earthengine authenticate` once.
Docs: https://developers.google.com/earth-engine/guides
"""
from __future__ import annotations

import argparse
import sys
import time

S2 = "COPERNICUS/S2_SR_HARMONIZED"
CS_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"


def parse_bbox(text: str) -> list[float]:
    try:
        w, s, e, n = (float(v) for v in text.split(","))
    except ValueError:
        sys.exit("--bbox must be 'west,south,east,north' in lon/lat degrees")
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        sys.exit("--bbox out of range or inverted (need w<e, s<n)")
    return [w, s, e, n]


def build_composite(ee, aoi, args):
    """Cloud-masked median composite + NDVI, all server-side."""
    s2 = ee.ImageCollection(S2).filterBounds(aoi).filterDate(args.start, args.end)
    if args.qa == "cs_cdf":
        cs = ee.ImageCollection(CS_PLUS)
        s2 = s2.linkCollection(cs, ["cs_cdf"])

        def mask(img):
            return img.updateMask(img.select("cs_cdf").gte(args.clear))
    else:                                   # SCL fallback
        def mask(img):
            scl = img.select("SCL")
            bad = (scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9))
                      .Or(scl.eq(10)).Or(scl.eq(11)))
            return img.updateMask(bad.Not())

    composite = s2.map(mask).median().clip(aoi)
    ndvi = composite.normalizedDifference(["B8", "B4"]).rename("NDVI")
    return s2, composite, ndvi


def main() -> None:
    p = argparse.ArgumentParser(description="S2 NDVI composite: stats + batch export.")
    p.add_argument("--project", required=True, help="registered Earth Engine Cloud project")
    p.add_argument("--bbox", required=True, help="west,south,east,north (lon/lat)")
    p.add_argument("--start", required=True, help="YYYY-MM-DD (inclusive)")
    p.add_argument("--end", required=True, help="YYYY-MM-DD (exclusive)")
    p.add_argument("--qa", choices=["cs_cdf", "scl"], default="cs_cdf",
                   help="cloud mask source (default Cloud Score+)")
    p.add_argument("--clear", type=float, default=0.60, help="cs_cdf clear threshold")
    p.add_argument("--scale", type=int, default=10, help="metres per pixel")
    p.add_argument("--crs", default=None, help="output CRS, e.g. EPSG:32737")
    p.add_argument("--stats", action="store_true", help="print mean NDVI for the AOI")
    p.add_argument("--export", choices=["none", "gcs", "drive", "asset"], default="none")
    p.add_argument("--bucket", help="GCS bucket for --export gcs")
    p.add_argument("--folder", default="gee_exports", help="Drive folder for --export drive")
    p.add_argument("--asset", help="asset id for --export asset")
    p.add_argument("--description", default="s2_ndvi")
    p.add_argument("--service-account", help="path to service-account JSON (ADC otherwise)")
    p.add_argument("--max-pixels", type=float, default=1e13)
    p.add_argument("--tile-scale", type=int, default=4)
    p.add_argument("--poll", action="store_true", help="wait for the export task")
    p.add_argument("--timeout", type=int, default=180, help="poll timeout in minutes")
    p.add_argument("--dry-run", action="store_true", help="print the plan, no EE calls")
    args = p.parse_args()

    bbox = parse_bbox(args.bbox)

    if args.dry_run:
        print("PLAN (dry run; nothing submitted)")
        print(f"  project     : {args.project}")
        print(f"  AOI         : {bbox}  (w,s,e,n lon/lat)")
        print(f"  window      : {args.start} .. {args.end} (end exclusive)")
        print(f"  collection  : {S2}")
        print(f"  cloud mask  : {args.qa} (clear>={args.clear})")
        print(f"  output      : NDVI composite, scale={args.scale}m, crs={args.crs or 'native'}")
        if args.export == "gcs" and not args.bucket:
            sys.exit("--export gcs requires --bucket")
        if args.export == "asset" and not args.asset:
            sys.exit("--export asset requires --asset")
        print(f"  export      : {args.export}"
              + (f" -> gs://{args.bucket}/{args.description}" if args.export == "gcs" else "")
              + (f" -> {args.asset}" if args.export == "asset" else ""))
        return

    try:
        import ee
    except ImportError:
        sys.exit("earthengine-api not installed: pip install earthengine-api")

    if args.service_account:
        import json
        with open(args.service_account) as fh:
            sa = json.load(fh)
        creds = ee.ServiceAccountCredentials(sa["client_email"], args.service_account)
        ee.Initialize(credentials=creds, project=args.project)
    else:
        ee.Initialize(project=args.project)       # ADC / ee.Authenticate() creds

    aoi = ee.Geometry.Rectangle(bbox, proj="EPSG:4326", geodesic=False)
    coll, composite, ndvi = build_composite(ee, aoi, args)

    count = coll.size().getInfo()
    print(f"scenes in window: {count}")
    if count == 0:
        sys.exit("no scenes for that AOI/window — check bbox lon/lat order and dates")

    if args.stats:
        stats = ndvi.reduceRegion(
            reducer=ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True),
            geometry=aoi, scale=args.scale, maxPixels=1e9,
            bestEffort=True, tileScale=args.tile_scale,
        )
        print("NDVI stats:", stats.getInfo())

    if args.export == "none":
        return

    image = ndvi.toFloat()
    region = aoi
    common = dict(description=args.description, region=region, scale=args.scale,
                  maxPixels=args.max_pixels)
    if args.crs:
        common["crs"] = args.crs

    if args.export == "gcs":
        if not args.bucket:
            sys.exit("--export gcs requires --bucket")
        task = ee.batch.Export.image.toCloudStorage(
            image=image, bucket=args.bucket, fileNamePrefix=args.description,
            fileFormat="GeoTIFF", **common)
    elif args.export == "drive":
        task = ee.batch.Export.image.toDrive(
            image=image, folder=args.folder, fileNamePrefix=args.description, **common)
    else:
        if not args.asset:
            sys.exit("--export asset requires --asset")
        task = ee.batch.Export.image.toAsset(
            image=image, assetId=args.asset, pyramidingPolicy={"NDVI": "mean"}, **common)

    task.start()
    task_id = task.status().get("id")
    print(f"task started: {task_id} — monitor with: earthengine task info {task_id}")

    if args.poll:
        deadline = time.time() + args.timeout * 60
        while True:
            st = task.status()
            state = st.get("state")
            print(f"[{state}] {st.get('description', '')}", file=sys.stderr)
            if state in ("COMPLETED", "FAILED", "CANCELLED"):
                if state != "COMPLETED":
                    print(f"error: {st.get('error_message')}", file=sys.stderr)
                    sys.exit(1)
                print("export completed")
                return
            if time.time() > deadline:
                sys.exit(f"timed out after {args.timeout} min (task {task_id} still {state})")
            time.sleep(30)


if __name__ == "__main__":
    main()
