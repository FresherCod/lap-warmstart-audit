"""Download OSM road ways (Overpass JSON) for each city into data/osm/<city>/ (own folder per source).
No identity sent; generic User-Agent; one request at a time with pauses. Files are untrusted data (parsed as JSON only)."""
import hashlib, json, os, sys, time, urllib.parse, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from osm_cities import CITIES, query, bbox
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "osm")
EPS = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
log = []
for c in CITIES:
    d = os.path.join(ROOT, c); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{c}_roads.json")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        print(c, "exists", flush=True); continue
    ok = False
    for attempt in range(3):
        for ep in EPS:
            try:
                req = urllib.request.Request(ep, data=urllib.parse.urlencode({"data": query(c)}).encode(),
                                             headers={"User-Agent": "research-script/0.1"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    raw = r.read()
                json.loads(raw)  # must parse
                open(path, "wb").write(raw)
                rec = {"city": c, "bbox": bbox(c), "endpoint": ep, "bytes": len(raw),
                       "sha256": hashlib.sha256(raw).hexdigest(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
                json.dump(rec, open(os.path.join(d, "SOURCE.json"), "w"), indent=1)
                print(c, "%.1f MB" % (len(raw) / 1e6), ep.split("/")[2], flush=True); ok = True; break
            except Exception as ex:
                print(c, ep.split("/")[2], "ERROR", str(ex)[:80], flush=True); time.sleep(15)
        if ok: break
    time.sleep(10)
