"""Ask Overpass for element counts only (no data download). No identity sent; generic User-Agent."""
import json, sys, time, urllib.parse, urllib.request
sys.path.insert(0, '.')
from osm_cities import CITIES, query, bbox
URL = "https://overpass-api.de/api/interpreter"
for c in CITIES:
    req = urllib.request.Request(URL, data=urllib.parse.urlencode({"data": query(c, True)}).encode(),
                                 headers={"User-Agent": "research-script/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.load(r)
        t = d["elements"][0]["tags"]
        nodes, ways = int(t.get("nodes", 0)), int(t.get("ways", 0))
        est = (nodes * 165 + ways * 420) / 1e6   # bytes/element calibrated on the HCM file (2.49 MB, 12,350 nodes, 2,958 ways)
        print(c, bbox(c), "nodes", nodes, "ways", ways, "est_MB %.1f" % est, flush=True)
    except Exception as ex:
        print(c, "ERROR", type(ex).__name__, str(ex)[:120], flush=True)
    time.sleep(5)
