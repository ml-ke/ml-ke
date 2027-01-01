# Earth Engine Python recipes

Verified against the official guides (developers.google.com/earth-engine/guides) and
the Cloud Score+ / export / reduceRegion reference pages.

## Geometry from a file (GeoJSON, bbox, or EE table)

```python
import json, ee

aoi = ee.Geometry(json.load(open("aoi.geojson"))["features"][0]["geometry"])
aoi = ee.Geometry.Rectangle([39.20, -4.75, 40.30, -2.85], proj="EPSG:4326", geodesic=False)
sites = ee.FeatureCollection("projects/my-project/assets/kaya_sites")   # uploaded table
```

`ee.Geometry(geojson)` accepts a GeoJSON geometry dict in lon/lat. If footprints are
in UTM, set the CRS explicitly (`ee.Geometry(..., proj="EPSG:32737")`) or reproject
in a GIS step first — EE computes in the projection you give the reducer.

## Masking: SCL fallback when Cloud Score+ is unavailable

```python
def mask_scl(img):
    scl = img.select("SCL")
    bad = scl.eq(3).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10)).Or(scl.eq(11))
    return img.updateMask(bad.Not())

s2_clean = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(aoi).filterDate("2025-01-01", "2025-04-01")
            .map(mask_scl))
```
SCL classes: 3 shadow, 4 vegetation, 5 bare, 6 water, 8/9 cloud, 10 cirrus, 11 snow.

## Monthly NDVI time series (server-side, one call)

```python
def monthly_ndvi(year, month):
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")
    img = (s2_clean.filterDate(start, end).median()
           .normalizedDifference(["B8", "B4"]).rename("NDVI"))
    return img.set({"system:time_start": start.millis(), "month": start.format("YYYY-MM")})

months = ee.ImageCollection([monthly_ndvi(2024, m) for m in range(1, 13)])
series = months.map(lambda img: img.reduceRegion(
    reducer=ee.Reducer.mean(), geometry=aoi, scale=20, maxPixels=1e9, bestEffort=True))
print(series.aggregate_array("month").getInfo())
print(series.aggregate_array("NDVI").getInfo())
```

## Per-feature time series → table export

```python
rows = months.map(lambda img: img.reduceRegions(
        collection=sites, reducer=ee.Reducer.mean(), scale=20, tileScale=4)
    .map(lambda f: f.set("month", img.get("month")))).flatten()

ee.batch.Export.table.toDrive(collection=rows, description="kaya_ndvi_monthly",
                              fileFormat="CSV").start()
```

## Linear trend (Sen-less least squares, per pixel)

```python
def add_time(img):
    t = ee.Image.constant(ee.Number(img.get("system:time_start")).divide(3.15576e10))  # years
    return img.addBands(t.rename("t"))

trend = (months.map(add_time).select(["t", "NDVI"])   # x then y, exactly two bands
         .reduce(ee.Reducer.linearFit()))     # bands: scale (slope), offset
slope = trend.select("scale").rename("NDVI_slope_per_year")
```
For a rank-based Sen's slope use `ee.Reducer.sensSlope()` (expects an array image —
see the API reference for the axis layout) or compute it per feature in Python from
the exported table.

## Supervised classification

```python
training = ee.FeatureCollection("projects/my-project/assets/training_points")  # has 'class'
bands = ["B2", "B3", "B4", "B8", "B11", "B12"]
composite = s2_clean.median().select(bands)

samples = composite.sampleRegions(collection=training, properties=["class"],
                                  scale=10, tileScale=4)
classifier = ee.Classifier.smileRandomForest(numberOfTrees=200, minLeafPopulation=2) \
                .train(features=samples, classProperty="class", inputProperties=bands)

classified = composite.classify(classifier)
print(classifier.confusionMatrix().getInfo())          # overall accuracy lives here

ee.batch.Export.image.toAsset(image=classified.byte(), description="lulc_rf",
                              assetId="projects/my-project/assets/lulc_rf",
                              region=aoi, scale=10, maxPixels=1e13).start()
```
Validate on held-out points: split before training and use
`classified.sampleRegions(validation)`, then compare in Python. Never report the
training confusion matrix as accuracy.

## Area per class

```python
areas = (ee.Image.pixelArea().divide(1e6)                 # km²
         .addBands(classified)
         .reduceRegion(reducer=ee.Reducer.sum().group(groupField=1, groupName="class"),
                       geometry=aoi, scale=10, maxPixels=1e9, tileScale=4))
print(areas.getInfo())
```

## SAR (Sentinel-1) quick look

```python
s1 = (ee.ImageCollection("COPERNICUS/S1_GRD")
      .filterBounds(aoi).filterDate("2025-01-01", "2025-04-01")
      .filter(ee.Filter.eq("instrumentMode", "IW"))
      .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
      .select("VV"))
smooth = s1.mean().focal_median(50, "circle", "meters")   # speckle suppression
```
S1 GRD values are dB. Filter by `orbitProperties_pass` (`ASCENDING`/`DESCENDING`)
before averaging — mixing passes smears the signal.

## Image vs region vs collection reducers

| Call | Use when |
|---|---|
| `image.reduceRegion` | one image, one AOI → dict of scalars |
| `image.reduceRegions` | one image, many features → FeatureCollection (one row per feature) |
| `collection.reduceRegion` | whole collection, one AOI (implicit stack) |
| `collection.map(f)` then `aggregate_array` | per-image scalars → Python list |
| `collection.reduceColumns` | column stats over a FeatureCollection |

## Mixing in external rasters (COG)

```bash
# register in place — no copy into EE storage
earthengine upload external_image --manifest manifest.json
```
```json
{"name":"projects/my-project/assets/planetpatch","tilesets":[{"id":"0",
 "sources":[{"uris":["gs://bucket/planetpatch.tif"]}]}],
 "properties":{},"startTime":"2025-01-01T00:00:00Z","endTime":"2025-12-31T00:00:00Z"}
```
Then `ee.Image("projects/my-project/assets/planetpatch")` — subject to COG
requirements (tiled, overviews, internal mask or alpha band) and the source bucket's
read permission for EE's service account.

## Interactive inspection (notebook)

```python
import geemap.core as geemap
m = geemap.Map()
m.add_layer(ndvi, {"min": -0.2, "max": 0.9, "palette": ["blue", "white", "green"]}, "NDVI")
m.centerObject(aoi, 10)
m
```
`ui.*` does not exist in Python. For charts use Matplotlib on exported tables, or
`geemap.chart` helpers.
