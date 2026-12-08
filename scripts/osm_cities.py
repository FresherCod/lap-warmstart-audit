"""City list and Overpass queries for the OSM road-network matrices (same road classes as the small Ho Chi Minh City extract used in the pilots).
Centers are approximate city centres chosen by the authors; box = +-0.05 deg lat, +-0.05/cos(lat) deg lon (~11 x 11 km)."""
import math
ROAD = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|"
        "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link")
CITIES = {
    "beijing": (39.9042, 116.4074), "new_york": (40.7549, -73.9840), "tokyo": (35.6812, 139.7671),
    "shenzhen": (22.5431, 114.0579), "berlin": (52.5200, 13.4050), "toronto": (43.6532, -79.3832),
    "rome": (41.9028, 12.4964), "hcm_large": (10.7769, 106.7009),
}
HALF = 0.05
def bbox(city):
    lat, lon = CITIES[city]; dl = HALF / math.cos(math.radians(lat))
    return (round(lat - HALF, 5), round(lon - dl, 5), round(lat + HALF, 5), round(lon + dl, 5))
def query(city, count=False):
    s, w, n, e = bbox(city)
    tail = "out count;" if count else "out body;"
    return f'[out:json][timeout:300];way["highway"~"^({ROAD})$"]({s},{w},{n},{e});(._;>;);{tail}'
