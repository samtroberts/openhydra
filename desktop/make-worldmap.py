#!/usr/bin/env python3
"""Make the land rows of desktop/ui/app/worldmap.js from Natural Earth's land outline.

    python3 -I desktop/make-worldmap.py /path/to/ne_110m_land.geojson

Prints one line of hex for each row of the map (60 digits = 240 cells of 1.5 degrees of longitude,
from 180 W); the 88 rows run from 75 N down to 57 S. A cell is land when at least four of nine
points spread over it fall inside a land polygon (even-odd over every ring, so lakes cut out as
holes stay water). Paste the rows into LAND in worldmap.js.

The outline: `ne_110m_land.geojson` from github.com/nvkelso/natural-earth-vector (Natural Earth,
public domain). Nothing is fetched by this script or by the app.
"""
import json
import sys

COLS, ROWS, CELL, TOP, SUB, NEED = 240, 88, 1.5, 75.0, 3, 4


def edges(path):
    out = []
    for feature in json.load(open(path, encoding="utf-8"))["features"]:
        geometry = feature["geometry"]
        polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
        for polygon in polygons:
            for ring in polygon:
                for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
                    if y1 != y2:
                        out.append((float(x1), float(y1), float(x2), float(y2)))
    return out


def crossings(all_edges, lat):
    xs = [x1 + (lat - y1) * (x2 - x1) / (y2 - y1) for x1, y1, x2, y2 in all_edges if (y1 > lat) != (y2 > lat)]
    xs.sort()
    return xs


def main():
    all_edges = edges(sys.argv[1])
    for row in range(ROWS):
        hits = [0] * COLS
        for i in range(SUB):
            xs = crossings(all_edges, TOP - (row + (i + 0.5) / SUB) * CELL)
            for col in range(COLS):
                for j in range(SUB):
                    lon = -180.0 + (col + (j + 0.5) / SUB) * CELL
                    # Inside when an odd number of crossings lie to the east.
                    lo, hi = 0, len(xs)
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if xs[mid] <= lon:
                            lo = mid + 1
                        else:
                            hi = mid
                    hits[col] += (len(xs) - lo) & 1
        bits = "".join("1" if h >= NEED else "0" for h in hits)
        print("".join("%x" % int(bits[k:k + 4], 2) for k in range(0, COLS, 4)))


if __name__ == "__main__":
    main()
