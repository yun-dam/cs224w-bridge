"""Plot the class-level schema of the Gates Brick model (blog/figures/gates_schema.png).

Every box is a Brick class with its number of instances, every arrow a relation between two classes with the
number of triples behind it. Counts are read from the Turtle file with rdflib; the layout is fixed by hand.
Point classes (sensors, setpoints, commands) and the server-room CRAC are left out.

Usage: python blog/code/figures/plot_gates_schema.py <gates_building-v3.ttl> [blog/figures/gates_schema.png]
"""
import collections
import sys

import matplotlib.pyplot as plt
import rdflib
from matplotlib.patches import FancyBboxPatch
from rdflib.namespace import RDF

TTL = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "blog/figures/gates_schema.png"
BRICK = "https://brickschema.org/schema/Brick#"
PREDICATES = ["feeds", "hasPart", "hasLocation", "meters"]  # one direction of each inverse pair
LEFT_OUT = {"CRAC"}

# class -> (x, y, group); y grows downwards
LAYOUT = {
    "Chilled_Water_System": (4.8, 0.0, "plant"),
    "Hot_Water_System": (12.5, 0.0, "plant"),
    "Chilled_Water_Coil": (4.8, 1.9, "equip"),
    "Fan_Coil_Unit": (8.3, 1.9, "equip"),
    "Hot_Water_Coil": (12.5, 1.9, "vav"),
    "Supply_Fan": (1.0, 2.1, "equip"),
    "Return_Fan": (1.0, 4.0, "equip"),
    "Economizer_Damper": (1.0, 5.9, "equip"),
    "Air_Handling_Unit": (4.8, 4.0, "equip"),
    "RVAV": (12.5, 4.0, "vav"),
    "HVAC_Zone": (16.4, 4.0, "vav"),
    "Site": (1.0, 7.7, "loc"),
    "Building": (4.8, 7.7, "loc"),
    "Floor": (12.5, 7.7, "loc"),
    "Space": (16.4, 7.7, "loc"),
    "Weather_Station": (1.0, 9.5, "equip"),
    "Building_Meter": (4.4, 9.5, "equip"),
    "Building_Electrical_Meter": (7.4, 9.5, "equip"),
}
NAMES = {"Air_Handling_Unit": "AHU", "RVAV": "VAV box (RVAV)", "Building_Electrical_Meter": "Electrical Meter"}
STYLE = {  # group -> (face, edge)
    "plant": ("#f7f6f2", "#a8a395"),
    "equip": ("#ffffff", "#c9c6bc"),
    "vav": ("#e8f0fc", "#2b74d9"),
    "loc": ("#f2f2f2", "#9a9a9a"),
}
INK, MUTED, BLUE, EDGE = "#1f1f1f", "#6b6b6b", "#2b74d9", "#8f8b80"
W, H = 2.2, 0.8  # box size in data units

g = rdflib.Graph()
g.parse(TTL, format="turtle")
points = set(g.objects(None, rdflib.URIRef(BRICK + "hasPoint")))
cls = {s: str(o)[len(BRICK):] for s, o in g.subject_objects(RDF.type)
       if str(o).startswith(BRICK) and s not in points}
n_inst = collections.Counter(cls.values())
n_edge = collections.Counter()
for p in PREDICATES:
    for s, o in g.subject_objects(rdflib.URIRef(BRICK + p)):
        a, b = cls.get(s), cls.get(o)
        if a and b and a not in LEFT_OUT and b not in LEFT_OUT:
            n_edge[(a, p, b)] += 1
missing = {c for c in n_inst if c not in LAYOUT and c not in LEFT_OUT}
assert not missing, f"classes without a position: {missing}"

plt.rcParams["font.family"] = ["Segoe UI", "Arial", "sans-serif"]
fig, ax = plt.subplots(figsize=(14, 8.4), dpi=150)
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
ax.set_xlim(-0.25, 17.65)
ax.set_ylim(10.1, -0.6)
ax.axis("off")

boxes = {}
for c, (x, y, grp) in LAYOUT.items():
    face, edge = STYLE[grp]
    box = FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0,rounding_size=0.12",
                         fc=face, ec=edge, lw=1.6 if grp == "vav" else 1.2, zorder=3)
    ax.add_patch(box)
    boxes[c] = box
    ax.text(x, y - 0.12, NAMES.get(c, c.replace("_", " ")), ha="center", va="center", fontsize=11.5,
            fontweight="bold", color=INK, zorder=4)
    ax.text(x, y + 0.2, f"{n_inst[c]:,}", ha="center", va="center", fontsize=10, color=MUTED, zorder=4)

LABEL_AT = {  # fraction along the visible part of the arrow, default 0.5
    ("RVAV", "hasPart", "Hot_Water_Coil"): 0.25,
    ("Fan_Coil_Unit", "feeds", "HVAC_Zone"): 0.86,
    ("Fan_Coil_Unit", "hasLocation", "Floor"): 0.6,
}


def edge_point(xa, ya, xb, yb):
    """Where the segment from the centre of box a towards b leaves box a."""
    dx, dy = xb - xa, yb - ya
    t = min(W / 2 / abs(dx) if dx else 1e9, H / 2 / abs(dy) if dy else 1e9)
    return xa + t * dx, ya + t * dy


for (a, p, b), n in n_edge.items():
    (xa, ya, _), (xb, yb, _) = LAYOUT[a], LAYOUT[b]
    vav = LAYOUT[a][2] == "vav" or (a == "Air_Handling_Unit" and b == "RVAV")
    color = BLUE if vav and n >= 384 else EDGE
    ax.annotate("", xy=(xb, yb), xytext=(xa, ya), zorder=2,
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28", color=color,
                                lw=2.2 if color == BLUE else 1.2, patchA=boxes[a], patchB=boxes[b],
                                shrinkA=1, shrinkB=2))
    sa, sb = edge_point(xa, ya, xb, yb), edge_point(xb, yb, xa, ya)
    t = LABEL_AT.get((a, p, b), 0.5)
    ax.text(sa[0] + t * (sb[0] - sa[0]), sa[1] + t * (sb[1] - sa[1]), f"{p} ({n:,})", ha="center",
            va="center", fontsize=9.5, family="monospace", color=BLUE if color == BLUE else MUTED, zorder=5,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))

fig.savefig(OUT, facecolor="white")
print("wrote", OUT, dict(n_edge))
