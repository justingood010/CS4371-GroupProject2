"""
Geometry helpers written from scratch (Task 4, reused in Task 8).

- haversine_km: great-circle distance between two points
- point_in_ring: ray-casting point-in-polygon test
- Neighbourhoods: loads the community-area GeoJSON and finds the area containing a point
"""
import json
import math
from pathlib import Path

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance in km between (lat1, lon1) and (lat2, lon2) along the Earth's surface."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def point_in_ring(x, y, ring):
    """
    Ray casting: shoot a ray from (x, y) to the right and count how many polygon
    edges it crosses. An odd count means the point is inside.
    ring is a list of [x, y] vertices (GeoJSON order: [longitude, latitude]).
    """
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        # Does edge (j -> i) straddle the horizontal line through y?
        if (yi > y) != (yj > y):
            # x-coordinate where the edge crosses that line
            x_cross = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def point_in_polygon(x, y, polygon):
    """GeoJSON Polygon = [outer ring, hole 1, hole 2, ...]. Inside the outer ring and not in a hole."""
    if not point_in_ring(x, y, polygon[0]):
        return False
    return not any(point_in_ring(x, y, hole) for hole in polygon[1:])


def point_in_geometry(x, y, geometry):
    if geometry["type"] == "Polygon":
        return point_in_polygon(x, y, geometry["coordinates"])
    if geometry["type"] == "MultiPolygon":
        return any(point_in_polygon(x, y, poly) for poly in geometry["coordinates"])
    raise ValueError(f"Unsupported geometry type {geometry['type']}")


def _bbox(geometry):
    polys = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
    xs = [pt[0] for poly in polys for pt in poly[0]]
    ys = [pt[1] for poly in polys for pt in poly[0]]
    return min(xs), min(ys), max(xs), max(ys)


NUMBER_FIELDS = ["area_numbe", "area_num_1", "area_number", "community_area"]
NAME_FIELDS = ["community", "community_name", "name"]


def _first_present(props, keys):
    for k in keys:
        if props.get(k) not in (None, ""):
            return props[k]
    raise KeyError(f"None of {keys} in properties {list(props)}")


class Neighbourhoods:
    """Chicago community areas: number, name and boundary for each."""

    def __init__(self, geojson_path="data/raw/community_areas.geojson"):
        gj = json.loads(Path(geojson_path).read_text(encoding="utf-8"))
        self.areas = []
        for feat in gj["features"]:
            props = feat["properties"]
            self.areas.append({
                "number": int(float(_first_present(props, NUMBER_FIELDS))),
                "name": str(_first_present(props, NAME_FIELDS)).title(),
                "geometry": feat["geometry"],
                "bbox": _bbox(feat["geometry"]),
            })

    def locate(self, lat, lon):
        """Return (area_number, area_name) containing the point, or (None, None) if outside the city."""
        for a in self.areas:
            minx, miny, maxx, maxy = a["bbox"]
            if not (minx <= lon <= maxx and miny <= lat <= maxy):
                continue  # quick reject before the full ray-casting test
            if point_in_geometry(lon, lat, a["geometry"]):
                return a["number"], a["name"]
        return None, None
