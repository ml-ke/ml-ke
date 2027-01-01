# Hub API research recipes (no CLI, no auth)

Goal: search/rank models and get exact param counts and download sizes from the public API.

```python
import json, urllib.request, urllib.parse

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "hermes"})
    return json.load(urllib.request.urlopen(req, timeout=60))

def search(q, sort="likes", n=15):
    u = ("https://huggingface.co/api/models?search=%s&sort=%s&direction=-1&limit=%d"
         % (urllib.parse.quote(q), sort, n))
    return get(u)

def detail(repo):
    d = get("https://huggingface.co/api/models/%s?blobs=true" % repo)
    files = d.get("siblings") or []
    return {
        "params": (d.get("safetensors") or {}).get("total"),
        "repo_gb": round(sum(f.get("size") or 0 for f in files) / 1e9, 1),
        "files": len(files),
        "gated": d.get("gated"), "likes": d.get("likes"), "downloads": d.get("downloads"),
        "created": (d.get("createdAt") or "")[:10],
    }
```

Notes:

- Write the script to scratch, run it once (`python3 script.py`), dump results to JSON with the `terminal` tool.
  This survives timeouts and keeps the execute_code tool-call budget untouched.
- Size ONE quant inside a multi-quant repo by filtering names:
  `[f for f in files if "Q4_K_M" in f["rfilename"]]`.
- `search=` matches id text only; tag filters use `?filter=<tag>`; tags are also on each search result item.
- `siblings[].rfilename` gives the file names — the basis for a manifest / sha256 checklist.
- Gated repos return 401 on the detail endpoint; search still lists them, so use search to confirm existence.
- Round decimal GB/TB (1e9 / 1e12), and always state that download size is not VRAM.
