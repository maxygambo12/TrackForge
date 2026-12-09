"""How far away each kind of object stops being drawn (KN5 lod_out, metres; 0 = always).

Without these, Assetto Corsa draws every tree, sign and guardrail of a 150 km road network
every frame, however far away. Kunos' own tracks give small and repeated objects a draw
distance; these follow the same idea. The distance is from the camera to the object's
centre, and objects are cut into chunks of 300-400 m, so each is set a little beyond the
point where it stops mattering. Ground, roads, bridges and water are always drawn.
Collision is unaffected: Assetto Corsa builds the physics from every 1WALL / 1ROAD mesh.
"""
from __future__ import annotations

# (name prefix, lod_out): first match wins; the names are the mesh names the build writes
LOD_RULES = (
    ("tree_trunks_far", 300.0),
    ("1WALL_tree_trunks", 450.0),
    ("trees", 900.0),
    ("street_zebra", 450.0),
    ("street_", 650.0),
    ("1WALL_poles", 650.0),
    ("1WALL_rail", 1100.0),
    ("1WALL_barrier", 1100.0),
    ("1WALL_bldg", 2600.0),
    ("bldg_roof", 2600.0),
)


def lod_out_for(name: str) -> float:
    for prefix, d in LOD_RULES:
        if name.startswith(prefix):
            return d
    return 0.0
