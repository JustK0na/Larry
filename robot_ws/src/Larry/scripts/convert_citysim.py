#!/usr/bin/env python3
"""
Convert Gazebo Classic osrf/citysim simple_city.world to a Gazebo Harmonic (ogre2) SDF world.

Repairs Gazebo Classic OGRE 1 materials and broken relative texture paths by emitting native
Gazebo Harmonic PBR (<albedo_map>) models referencing the official OpenRobotics Fuel meshes
and textures directly.

Default settings extract a laptop-friendly downtown intersection (~45 m radius around (45, 0))
with ~35 textured models, dark-asphalt roads with yellow dashed centerlines and crosswalks,
concrete sidewalks, and disabled dynamic shadows.

On a stronger PC (e.g. WSL2 gaming PC), run with --full --shadows to export the entire city.
"""

import argparse
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.dom import minidom

FUEL_BASE = "https://fuel.gazebosim.org/1.0/openrobotics/models"

# Verified OpenRobotics Fuel model names (used for models whose textures already work cleanly)
FUEL_MODEL_MAP = {
    "ambulance": "Ambulance",
    "apartment": "Apartment",
    "bus": "Bus",
    "cardboard_box": "Cardboard Box",
    "cinder_block": "Cinder Block",
    "cinder_block_2": "Cinder Block 2",
    "collapsed_industrial": "Collapsed industrial building",
    "construction_barrel": "Construction Barrel",
    "construction_cone": "Construction Cone",
    "drc_practice_angled_barrier_45": "DRC Practice: Angled Barrier 45",
    "drc_practice_orange_jersey_barrier": "DRC Practice: Orange Jersey Barrier",
    "dumpster": "Dumpster",
    "fast_food": "Fast Food",
    "fire_hydrant": "Fire hydrant",
    "fire_station": "Fire station",
    "fire_truck": "Fire truck",
    "fountain": "Fountain",
    "gas_station": "Gas Station",
    "grocery_store": "Grocery store",
    "hatchback": "Hatchback",
    "hatchback_blue": "Hatchback blue",
    "hatchback_red": "Hatchback red",
    "house_1": "House 1",
    "house_2": "House 2",
    "house_3": "House 3",
    "lamp_post": "Lamp Post",
    "law_office": "Law office",
    "oak_tree": "Oak tree",
    "osrf_first_office": "OSRF First Office",
    "parking_garage": "Parking garage",
    "person_standing": "Person - Standing",
    "pickup": "Pickup",
    "pine_tree": "Pine Tree",
    "playground": "Playground",
    "police_station": "Police Station",
    "post_office": "Post office",
    "postbox": "Postbox",
    "powerplant": "Powerplant",
    "radio_tower": "Radio tower",
    "salon": "Salon",
    "school": "School",
    "stop_light_post": "Stop light post",
    "stop_sign": "Stop Sign",
    "suv": "SUV",
    "thrift_shop": "Thrift shop",
    "tower_crane": "Tower crane",
}

# Local package models (in robot_ws/src/Larry/models/) with fixed .mtl texture paths
LOCAL_FIXED_MODELS = {
    "hatchback_red": "model://hatchback_red",
    "hatchback_blue": "model://hatchback_blue",
}

# Models whose upstream Fuel SDF uses Gazebo Classic OGRE 1 <script> tags or broken relative
# texture paths in .dae. We emit native Gazebo Harmonic PBR <model> definitions pointing
# to the exact Fuel mesh + diffuse texture URIs so ogre2 renders full colors & textures.
PBR_REPAIRED_MODELS = {
    "ambulance": {
        "mesh": f"{FUEL_BASE}/ambulance/4/files/meshes/ambulance.obj",
        "scale": "0.0254 0.0254 0.0254",
        "albedo": f"{FUEL_BASE}/ambulance/4/files/materials/textures/ambulance.png",
        "roughness": 0.4,
        "metalness": 0.15,
    },
    "house_1": {
        "mesh": f"{FUEL_BASE}/house 1/3/files/meshes/house_1.dae",
        "scale": "1.5 1.5 1.5",
        "albedo": f"{FUEL_BASE}/house 1/3/files/materials/textures/House_1_Diffuse.png",
        "roughness": 0.85,
        "metalness": 0.0,
    },
    "house_2": {
        "mesh": f"{FUEL_BASE}/house 2/3/files/meshes/house_2.dae",
        "scale": "1.5 1.5 1.5",
        "albedo": f"{FUEL_BASE}/house 2/3/files/materials/textures/House_2_Diffuse.png",
        "roughness": 0.85,
        "metalness": 0.0,
    },
    "fast_food": {
        "mesh": f"{FUEL_BASE}/fast food/3/files/meshes/fast_food.dae",
        "scale": "3 3 2",
        "link_pose": "0 0 3.15931296 0 0 0",
        "albedo": f"{FUEL_BASE}/fast food/3/files/materials/textures/FastFood_Diffuse.png",
        "roughness": 0.8,
        "metalness": 0.05,
    },
    "law_office": {
        "mesh": f"{FUEL_BASE}/law office/3/files/meshes/law_office.dae",
        "collision_box": ("6.844013 5.431647 13.924873", "0 0 6.962436 0 0 0"),
        "albedo": f"{FUEL_BASE}/law office/3/files/materials/textures/law_office_diffuse.jpg",
        "roughness": 0.8,
        "metalness": 0.05,
    },
    "salon": {
        "mesh": f"{FUEL_BASE}/salon/3/files/meshes/salon.dae",
        "visual_pose": "0 -0.90360491 0 0 0 0",
        "collision_box": ("7.212969 5.378752 11.389387", "0 0 5.694694 0 0 0"),
        "albedo": f"{FUEL_BASE}/salon/3/files/materials/textures/salon_diffuse.jpg",
        "roughness": 0.8,
        "metalness": 0.05,
    },
    "thrift_shop": {
        "mesh": f"{FUEL_BASE}/thrift shop/3/files/meshes/thrift_shop.dae",
        "visual_pose": "0 -0.912490988 0 0 0 0",
        "collision_box": ("7.212969 5.378752 11.389387", "0 0 5.694694 0 0 0"),
        "albedo": f"{FUEL_BASE}/thrift shop/3/files/materials/textures/thrift_shop_diffuse.jpg",
        "roughness": 0.8,
        "metalness": 0.05,
    },
    "dumpster": {
        "mesh": f"{FUEL_BASE}/dumpster/3/files/meshes/dumpster.dae",
        "scale": "1.5 1.5 1.5",
        "albedo": f"{FUEL_BASE}/dumpster/3/files/materials/textures/Dumpster_Diffuse.png",
        "roughness": 0.7,
        "metalness": 0.2,
    },
    "stop_sign": {
        "mesh": f"{FUEL_BASE}/stop sign/3/files/meshes/stop_sign.dae",
        "albedo": f"{FUEL_BASE}/stop sign/3/files/materials/textures/StopSign_Diffuse.png",
        "roughness": 0.5,
        "metalness": 0.2,
    },
    "postbox": {
        "mesh": f"{FUEL_BASE}/postbox/3/files/meshes/postbox.dae",
        "albedo": f"{FUEL_BASE}/postbox/3/files/materials/textures/postbox_diffuse.jpg",
        "roughness": 0.6,
        "metalness": 0.2,
    },
    "radio_tower": {
        "mesh": f"{FUEL_BASE}/radio tower/3/files/meshes/radio_tower.dae",
        "albedo": f"{FUEL_BASE}/radio tower/3/files/materials/textures/radio_tower_diffuse.jpg",
        "roughness": 0.7,
        "metalness": 0.3,
    },
}

CLUTTER_MODELS = {"cafe_table", "telephone_pole"}
TREE_MODELS = {"oak_tree", "pine_tree"}
SKIP_MODELS = {
    "city_terrain",
    "ocean",
    "prius_hybrid_sensors",
    "gazebo",
    "pier",
    "reactor",
    "truss_bridge",
    "robocup_3Dsim_field",
    "stop_light_post",  # Upstream Fuel model references broken classic model://stop_light
}


def fuel_uri(model_key: str) -> str | None:
    fuel_name = FUEL_MODEL_MAP.get(model_key)
    if not fuel_name:
        return None
    return f"https://fuel.gazebosim.org/1.0/OpenRobotics/models/{fuel_name}"


def add_pbr_material(vis: ET.Element, albedo_uri: str, roughness: float = 0.75, metalness: float = 0.05):
    mat = ET.SubElement(vis, "material")
    ET.SubElement(mat, "ambient").text = "1.0 1.0 1.0 1"
    ET.SubElement(mat, "diffuse").text = "1.0 1.0 1.0 1"
    ET.SubElement(mat, "specular").text = "0.2 0.2 0.2 1"
    pbr = ET.SubElement(mat, "pbr")
    metal = ET.SubElement(pbr, "metal")
    ET.SubElement(metal, "albedo_map").text = albedo_uri
    ET.SubElement(metal, "roughness").text = str(roughness)
    ET.SubElement(metal, "metalness").text = str(metalness)


def build_pbr_repaired_model(mname: str, pose_fmt: str, spec: dict) -> ET.Element:
    model = ET.Element("model", {"name": mname})
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = pose_fmt
    link = ET.SubElement(model, "link", {"name": "link"})
    if "link_pose" in spec:
        ET.SubElement(link, "pose").text = spec["link_pose"]

    # Collision
    col = ET.SubElement(link, "collision", {"name": "collision"})
    if "collision_box" in spec:
        size_str, cpose_str = spec["collision_box"]
        ET.SubElement(col, "pose").text = cpose_str
        cgeom = ET.SubElement(col, "geometry")
        cbox = ET.SubElement(cgeom, "box")
        ET.SubElement(cbox, "size").text = size_str
    else:
        if "collision_pose" in spec:
            ET.SubElement(col, "pose").text = spec["collision_pose"]
        cgeom = ET.SubElement(col, "geometry")
        cmesh = ET.SubElement(cgeom, "mesh")
        ET.SubElement(cmesh, "uri").text = spec["mesh"]
        if "scale" in spec:
            ET.SubElement(cmesh, "scale").text = spec["scale"]

    # Visual(s) with native Gazebo Harmonic PBR albedo maps
    if "submeshes" in spec:
        for vis_name, submesh_name, albedo_uri, rough, metal_val in spec["submeshes"]:
            vis = ET.SubElement(link, "visual", {"name": vis_name})
            if "visual_pose" in spec:
                ET.SubElement(vis, "pose").text = spec["visual_pose"]
            vgeom = ET.SubElement(vis, "geometry")
            vmesh = ET.SubElement(vgeom, "mesh")
            ET.SubElement(vmesh, "uri").text = spec["mesh"]
            sub = ET.SubElement(vmesh, "submesh")
            ET.SubElement(sub, "name").text = submesh_name
            if "scale" in spec:
                ET.SubElement(vmesh, "scale").text = spec["scale"]
            add_pbr_material(vis, albedo_uri, rough, metal_val)
    else:
        vis = ET.SubElement(link, "visual", {"name": "visual"})
        if "visual_pose" in spec:
            ET.SubElement(vis, "pose").text = spec["visual_pose"]
        vgeom = ET.SubElement(vis, "geometry")
        vmesh = ET.SubElement(vgeom, "mesh")
        ET.SubElement(vmesh, "uri").text = spec["mesh"]
        if "scale" in spec:
            ET.SubElement(vmesh, "scale").text = spec["scale"]
        add_pbr_material(vis, spec["albedo"], spec.get("roughness", 0.75), spec.get("metalness", 0.05))

    return model


def clip_segment_to_box(x1, y1, x2, y2, xmin, xmax, ymin, ymax):
    """Clip an axis-aligned road segment to [xmin, xmax] x [ymin, ymax]."""
    if abs(x1 - x2) < 1e-3:  # Vertical (N-S) road
        if not (xmin <= x1 <= xmax):
            return None
        ny1 = max(min(y1, y2), ymin)
        ny2 = min(max(y1, y2), ymax)
        if ny2 - ny1 < 1.0:
            return None
        return (x1, ny1, x2, ny2)
    if abs(y1 - y2) < 1e-3:  # Horizontal (E-W) road
        if not (ymin <= y1 <= ymax):
            return None
        nx1 = max(min(x1, x2), xmin)
        nx2 = min(max(x1, x2), xmax)
        if nx2 - nx1 < 1.0:
            return None
        return (nx1, y1, nx2, y2)
    return (x1, y1, x2, y2)


def add_visual_box(link: ET.Element, name: str, pose: str, size: str, rgba: str):
    vis = ET.SubElement(link, "visual", {"name": name})
    ET.SubElement(vis, "pose").text = pose
    geom = ET.SubElement(vis, "geometry")
    box = ET.SubElement(geom, "box")
    ET.SubElement(box, "size").text = size
    mat = ET.SubElement(vis, "material")
    ET.SubElement(mat, "ambient").text = rgba
    ET.SubElement(mat, "diffuse").text = rgba
    ET.SubElement(mat, "specular").text = "0.08 0.08 0.08 1"


def build_road_model(name: str, x1: float, y1: float, x2: float, y2: float, z: float, width: float) -> ET.Element:
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    yaw = math.atan2(dy, dx)

    model = ET.Element("model", {"name": name})
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = f"{cx:.3f} {cy:.3f} {z:.4f} 0 0 {yaw:.6f}"
    link = ET.SubElement(model, "link", {"name": "link"})

    # Asphalt surface (visual only; ground_plane handles flat road collision smoothly)
    add_visual_box(
        link,
        "asphalt",
        "0 0 0 0 0 0",
        f"{length:.3f} {width:.3f} 0.01",
        "0.18 0.18 0.20 1",
    )

    # White outer edge lines
    edge_y = width / 2.0 - 0.25
    add_visual_box(link, "edge_left", f"0 {edge_y:.3f} 0.006 0 0 0", f"{length:.3f} 0.14 0.002", "0.90 0.90 0.90 1")
    add_visual_box(link, "edge_right", f"0 {-edge_y:.3f} 0.006 0 0 0", f"{length:.3f} 0.14 0.002", "0.90 0.90 0.90 1")

    # Dashed yellow centerline
    dash_len = 3.0
    gap_len = 3.0
    step = dash_len + gap_len
    pos = -length / 2.0 + 2.0
    idx = 0
    while pos + dash_len < length / 2.0 - 2.0:
        add_visual_box(
            link,
            f"dash_{idx}",
            f"{pos + dash_len / 2.0:.3f} 0 0.007 0 0 0",
            f"{dash_len:.2f} 0.16 0.002",
            "0.95 0.78 0.12 1",
        )
        pos += step
        idx += 1

    return model


def build_crosswalk_group(cx: float, cy: float, z: float) -> ET.Element:
    """Add crisp white crosswalk zebra stripes around the main intersection."""
    model = ET.Element("model", {"name": "intersection_crosswalks"})
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = f"{cx:.3f} {cy:.3f} {z:.4f} 0 0 0"
    link = ET.SubElement(model, "link", {"name": "link"})

    for side, y_off in [("north", 5.8), ("south", -5.8)]:
        for i, x_off in enumerate([-2.6, -1.56, -0.52, 0.52, 1.56, 2.6]):
            add_visual_box(link, f"cw_{side}_{i}", f"{x_off:.2f} {y_off:.2f} 0 0 0 0", "0.48 2.4 0.003", "0.92 0.92 0.92 1")

    for side, x_off in [("east", 5.4), ("west", -5.4)]:
        for i, y_off in enumerate([-3.0, -1.8, -0.6, 0.6, 1.8, 3.0]):
            add_visual_box(link, f"cw_{side}_{i}", f"{x_off:.2f} {y_off:.2f} 0 0 0 0", "2.4 0.48 0.003", "0.92 0.92 0.92 1")

    return model


def convert(
    input_path: Path,
    output_path: Path,
    center_x: float = 45.0,
    center_y: float = 0.0,
    radius: float | None = 45.0,
    max_trees: int = 10,
    shadows: bool = False,
):
    src_root = ET.parse(input_path).getroot()
    src_world = src_root.find("world")
    if src_world is None:
        raise RuntimeError(f"No <world> tag found in {input_path}")

    sdf = ET.Element("sdf", {"version": "1.10"})
    world = ET.SubElement(sdf, "world", {"name": "simple_city_harmonic"})

    physics = ET.SubElement(world, "physics", {"name": "2ms", "type": "ignored"})
    ET.SubElement(physics, "max_step_size").text = "0.002"
    ET.SubElement(physics, "real_time_factor").text = "1.0"
    ET.SubElement(physics, "real_time_update_rate").text = "500"

    ET.SubElement(world, "plugin", {"filename": "gz-sim-physics-system", "name": "gz::sim::systems::Physics"})
    ET.SubElement(world, "plugin", {"filename": "gz-sim-user-commands-system", "name": "gz::sim::systems::UserCommands"})
    ET.SubElement(world, "plugin", {"filename": "gz-sim-scene-broadcaster-system", "name": "gz::sim::systems::SceneBroadcaster"})
    sensors_plugin = ET.SubElement(world, "plugin", {"filename": "gz-sim-sensors-system", "name": "gz::sim::systems::Sensors"})
    ET.SubElement(sensors_plugin, "render_engine").text = "ogre2"

    ET.SubElement(world, "gravity").text = "0 0 -9.8"
    ET.SubElement(world, "atmosphere", {"type": "adiabatic"})

    scene = ET.SubElement(world, "scene")
    ET.SubElement(scene, "ambient").text = "0.55 0.55 0.58 1"
    ET.SubElement(scene, "background").text = "0.62 0.78 0.94 1"
    ET.SubElement(scene, "shadows").text = "true" if shadows else "false"
    ET.SubElement(scene, "grid").text = "false"
    sky = ET.SubElement(scene, "sky")
    clouds = ET.SubElement(sky, "clouds")
    ET.SubElement(clouds, "speed").text = "1"

    sun = ET.SubElement(world, "light", {"type": "directional", "name": "sun"})
    ET.SubElement(sun, "cast_shadows").text = "true" if shadows else "false"
    ET.SubElement(sun, "pose").text = "0 0 100 0 0 0"
    ET.SubElement(sun, "diffuse").text = "0.95 0.93 0.88 1"
    ET.SubElement(sun, "specular").text = "0.25 0.25 0.25 1"
    ET.SubElement(sun, "direction").text = "-0.45 0.25 -0.85"

    # Flat ground plane at z = 5.01 (matches all citysim asset elevations)
    ground = ET.SubElement(world, "model", {"name": "city_ground"})
    ET.SubElement(ground, "static").text = "true"
    ET.SubElement(ground, "pose").text = f"{center_x:.1f} {center_y:.1f} 5.01 0 0 0"
    glink = ET.SubElement(ground, "link", {"name": "link"})
    gcol = ET.SubElement(glink, "collision", {"name": "collision"})
    gcol_geom = ET.SubElement(gcol, "geometry")
    gcol_plane = ET.SubElement(gcol_geom, "plane")
    ET.SubElement(gcol_plane, "normal").text = "0 0 1"
    ET.SubElement(gcol_plane, "size").text = "500 500"
    gvis = ET.SubElement(glink, "visual", {"name": "visual"})
    gvis_geom = ET.SubElement(gvis, "geometry")
    gvis_plane = ET.SubElement(gvis_geom, "plane")
    ET.SubElement(gvis_plane, "normal").text = "0 0 1"
    ET.SubElement(gvis_plane, "size").text = "500 500"
    gmat = ET.SubElement(gvis, "material")
    ET.SubElement(gmat, "ambient").text = "0.32 0.42 0.26 1"
    ET.SubElement(gmat, "diffuse").text = "0.35 0.46 0.28 1"
    ET.SubElement(gmat, "specular").text = "0.05 0.05 0.05 1"

    pad = 8.0
    if radius is not None:
        xmin, xmax = center_x - radius - pad, center_x + radius + pad
        ymin, ymax = center_y - radius - pad, center_y + radius + pad
    else:
        xmin, xmax, ymin, ymax = -200.0, 200.0, -200.0, 200.0

    # Convert <road> elements into asphalt models
    road_count = 0
    for road in src_world.findall("road"):
        rname = road.attrib.get("name", f"road_{road_count}")
        if rname == "sandy_path":
            continue
        pts = road.findall("point")
        if len(pts) != 2:
            continue
        p1 = [float(v) for v in pts[0].text.split()]
        p2 = [float(v) for v in pts[1].text.split()]
        width = float(road.findtext("width", "7.4"))
        clipped = clip_segment_to_box(p1[0], p1[1], p2[0], p2[1], xmin, xmax, ymin, ymax)
        if clipped is None:
            continue
        cx1, cy1, cx2, cy2 = clipped
        z_road = 5.016 if abs(p1[0] - p2[0]) < 1e-3 else 5.018
        world.append(build_road_model(rname, cx1, cy1, cx2, cy2, z_road, width))
        road_count += 1

    world.append(build_crosswalk_group(center_x, center_y, 5.026))

    # Keep sidewalks inside crop box as visual-only concrete slabs (no <collision>, like roads/crosswalks,
    # so Larry rides smoothly on ground_plane at z=5.01 without snagging wheels on concave polyline edges)
    sidewalk_height = 0.03
    sidewalk_count = 0
    for model in src_world.findall("model"):
        mname = model.attrib.get("name", "")
        if not mname.startswith("sidewalk"):
            continue
        pts = []
        for pt in model.findall(".//polyline/point"):
            vals = [float(v) for v in pt.text.split()]
            pts.append((vals[0], vals[1]))
        if not pts:
            continue
        if radius is not None:
            if not any(math.hypot(px - center_x, py - center_y) <= radius + 5.0 for px, py in pts):
                continue

        new_m = ET.fromstring(ET.tostring(model, encoding="unicode"))
        for link_el in new_m.findall("link"):
            for col_el in list(link_el.findall("collision")):
                link_el.remove(col_el)
        for h_el in new_m.findall(".//polyline/height"):
            h_el.text = f"{sidewalk_height:.2f}"
        for vis in new_m.findall(".//visual"):
            old_mat = vis.find("material")
            if old_mat is not None:
                vis.remove(old_mat)
            mat = ET.SubElement(vis, "material")
            ET.SubElement(mat, "ambient").text = "0.70 0.70 0.68 1"
            ET.SubElement(mat, "diffuse").text = "0.76 0.76 0.73 1"
            ET.SubElement(mat, "specular").text = "0.08 0.08 0.08 1"
        world.append(new_m)
        sidewalk_count += 1

    # Filter and remap <include> models (with PBR repairs where upstream Fuel scripts are broken)
    prop_entries = []
    tree_entries = []
    skipped = set()
    repaired_count = 0

    for inc in src_world.findall("include"):
        raw_uri = (inc.findtext("uri") or "").strip()
        if not raw_uri.startswith("model://"):
            continue
        mkey = raw_uri.replace("model://", "")
        if mkey in SKIP_MODELS:
            continue
        if radius is not None and mkey in CLUTTER_MODELS:
            continue

        pose_str = (inc.findtext("pose") or "0 0 0 0 0 0").strip()
        pose_vals = [float(v) for v in pose_str.split()]
        # Lower props that sat on top of the original 0.15 m sidewalk (z=5.16) so they rest flush on the 0.03 m sidewalk
        if abs(pose_vals[2] - 5.16) < 0.02:
            pose_vals[2] = 5.01 + sidewalk_height
        dist = math.hypot(pose_vals[0] - center_x, pose_vals[1] - center_y)
        if radius is not None and dist > radius:
            continue

        furi = fuel_uri(mkey)
        if not furi and mkey not in PBR_REPAIRED_MODELS:
            skipped.add(mkey)
            continue

        mname = (inc.findtext("name") or f"{mkey}_{len(prop_entries)}").strip()
        entry = (dist, mkey, mname, furi, " ".join(f"{v:.4f}" for v in pose_vals))
        if mkey in TREE_MODELS:
            tree_entries.append(entry)
        else:
            prop_entries.append(entry)

    tree_entries.sort(key=lambda x: x[0])
    if radius is not None and max_trees is not None:
        tree_entries = tree_entries[:max_trees]

    for _, mkey, mname, furi, pose_fmt in prop_entries + tree_entries:
        if mkey in LOCAL_FIXED_MODELS:
            inc_el = ET.SubElement(world, "include")
            ET.SubElement(inc_el, "uri").text = LOCAL_FIXED_MODELS[mkey]
            ET.SubElement(inc_el, "name").text = mname
            ET.SubElement(inc_el, "pose").text = pose_fmt
            repaired_count += 1
        elif mkey in PBR_REPAIRED_MODELS:
            world.append(build_pbr_repaired_model(mname, pose_fmt, PBR_REPAIRED_MODELS[mkey]))
            repaired_count += 1
        else:
            inc_el = ET.SubElement(world, "include")
            ET.SubElement(inc_el, "uri").text = furi
            ET.SubElement(inc_el, "name").text = mname
            ET.SubElement(inc_el, "pose").text = pose_fmt

    raw_xml = ET.tostring(sdf, encoding="unicode")
    pretty_xml = minidom.parseString(raw_xml).toprettyxml(indent="  ")
    lines = [line for line in pretty_xml.splitlines() if line.strip()]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Generated: {output_path}")
    print(f"  Center=({center_x}, {center_y}), Radius={radius}, Shadows={shadows}")
    print(f"  Roads={road_count}, Sidewalks={sidewalk_count}, Props={len(prop_entries)} (PBR-repaired={repaired_count}), Trees={len(tree_entries)}")
    if skipped:
        print(f"  Skipped unmapped classic models: {sorted(skipped)}")


def main():
    pkg_worlds = Path(__file__).resolve().parent.parent / "worlds"
    parser = argparse.ArgumentParser(description="Convert citysim simple_city.world to Gazebo Harmonic SDF.")
    parser.add_argument("--input", type=Path, default=pkg_worlds / "citysim" / "worlds" / "simple_city.world")
    parser.add_argument("--output", type=Path, default=pkg_worlds / "simple_city_harmonic.sdf")
    parser.add_argument("--center", type=float, nargs=2, default=[45.0, 0.0], metavar=("X", "Y"))
    parser.add_argument("--radius", type=float, default=45.0, help="Crop radius in meters around center")
    parser.add_argument("--full", action="store_true", help="Export full uncropped city (for high-end PCs)")
    parser.add_argument("--max-trees", type=int, default=10, help="Max trees inside cropped area")
    parser.add_argument("--shadows", action="store_true", help="Enable real-time shadows")
    args = parser.parse_args()

    convert(
        input_path=args.input,
        output_path=args.output,
        center_x=args.center[0],
        center_y=args.center[1],
        radius=None if args.full else args.radius,
        max_trees=None if args.full else args.max_trees,
        shadows=args.shadows,
    )


if __name__ == "__main__":
    main()
