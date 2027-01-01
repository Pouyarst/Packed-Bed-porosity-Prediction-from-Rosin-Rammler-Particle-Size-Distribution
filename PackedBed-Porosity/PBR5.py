import bpy
import math
import random
import pandas as pd
import numpy as np
import os


def generate_circle_point(diameter):
    angle = random.uniform(0, 1) * (math.pi * 2)
    radius = random.uniform(0, diameter / 2)
    x_coord = math.cos(angle) * radius
    y_coord = math.sin(angle) * radius
    return x_coord, y_coord


def clear_scene():
    for obj in bpy.context.scene.objects:
        if obj.type == 'MESH':
            obj.modifiers.clear()
    if bpy.context.scene.rigidbody_world:
        bpy.ops.ptcache.free_bake_all()
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()


def setup_scene(LF, substep):
    if not bpy.context.scene.rigidbody_world:
        bpy.ops.rigidbody.world_add()
    bpy.context.scene.frame_set(LF)
    bpy.context.scene.rigidbody_world.point_cache.frame_end = LF
    bpy.context.scene.rigidbody_world.substeps_per_frame = substep


def create_spheres(sizes, DS, L_reactor):
    n = len(sizes)
    for i in range(n):
        x_values, y_values = generate_circle_point(DS)
        dS = sizes[i]
        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=dS, enter_editmode=False, align='WORLD',
            location=(x_values, y_values, 10 * L_reactor + i * 10),
            scale=(1, 1, 1)
        )
        sphere = bpy.context.object
        # store the actual radius on the object so we can export it later
        try:
            sphere["radius"] = float(dS)
        except Exception:
            pass

        bpy.context.view_layer.objects.active = sphere
        sphere.select_set(True)
        bpy.ops.rigidbody.objects_add(type='ACTIVE')
        sphere.rigid_body.mass = dS**3
        sphere.rigid_body.friction = 0.5
        sphere.rigid_body.restitution = 0.1
        sphere.rigid_body.collision_shape = 'SPHERE'
    print("Spheres are generated")


def create_cylinder(DS, L_reactor):
    bpy.ops.mesh.primitive_cylinder_add(
        radius=DS,
        depth=14 * L_reactor,
        location=(0, 0, 7 * L_reactor)
    )
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='DESELECT')
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.context.active_object.data.polygons[30].select = True
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.delete(type='FACE')
    bpy.ops.object.mode_set(mode='OBJECT')
    cylinder = bpy.context.object
    bpy.context.view_layer.objects.active = cylinder
    cylinder.select_set(True)
    bpy.ops.rigidbody.objects_add(type='PASSIVE')
    cylinder.rigid_body.friction = 0.5
    cylinder.rigid_body.restitution = 0.1
    cylinder.rigid_body.collision_shape = 'MESH'
    print("Cylinder is generated")


def export_to_excel(j, address, objects):
    # build a proper file path; works whether address ends with slash or not
    excel_path = os.path.join(address, f"{j}.xlsx")
    object_data = {"Object Name": [], "X": [], "Y": [], "Z": [], "R": []}
    bpy.context.scene.frame_set(bpy.context.scene.frame_end)
    for obj in objects:
        # skip non-meshes just in case
        if obj.type != 'MESH':
            continue
        # if cylinder still exists, skip it
        if obj.name.lower().startswith("cylinder"):
            continue
        location = obj.matrix_world.translation
        object_data["Object Name"].append(obj.name)
        object_data["X"].append(location.x)
        object_data["Y"].append(location.y)
        object_data["Z"].append(location.z)
        # read back radius from custom property; fallback to NaN if missing
        R_val = obj.get("radius", float("nan"))
        try:
            R_val = float(R_val)
        except Exception:
            R_val = float("nan")
        object_data["R"].append(R_val)

    df = pd.DataFrame(object_data)
    # ensure parent directory exists to avoid "non-existent directory" errors
    os.makedirs(os.path.dirname(excel_path), exist_ok=True)
    df.to_excel(excel_path, index=False)
    print(f"Object locations exported to {excel_path}")
    return excel_path


def calculate_porosity(df, DS, sizes):
    top_2_z = max(df['Z'])  # Maximum height of the spheres
    V_R = math.pi * (DS ** 2) * top_2_z

    s = 0.0
    for i in sizes:
        s += (4.0 / 3.0) * math.pi * (i ** 3)

    V_total_spheres = s
    porosity = 1.0 - (V_total_spheres / V_R)
    return porosity


def export_to_dae(j, address):
    exportlocation = os.path.join(address, f"{j}.dae")
    os.makedirs(os.path.dirname(exportlocation), exist_ok=True)
    bpy.ops.wm.collada_export(filepath=exportlocation)
    print(f"Exported to {exportlocation}")


def sample_rosin_ramm(n, k, scale=1.0):
    """
    Sample radii from a Rosin–Rammler (Weibull) distribution.

    F(d) = 1 - exp(-(d/scale)^k)
    Using numpy's Weibull: np.random.weibull(k) * scale
    """
    return np.random.weibull(k, size=n) * scale


# ===================== MAIN EXECUTION =====================

# We keep ratio fixed at 10 and generate 20 reactors
# with k increasing by 0.05 each time.

LF = 2500
substep = 50

address = "C:\\datasetr2\\case1\\path\\packed"
export_address = "C:\\datasetr2\\case1\\mesh"

porosity_results = []
dSm = 1  # reference radius (used in DS and n calculation)

ratio = 10.0               # reactor radius / reference radius
num_reactors = 50        # total reactors
k_start = 2          # initial k
k_step = 0.2              # increment per reactor

for i in range(num_reactors):
    # shape parameter k of Rosin–Rammler
    k_param = k_start + i * k_step

    clear_scene()
    setup_scene(LF, substep)

    d_ratio = ratio
    DS = dSm * d_ratio          # cylinder radius
    L_reactor = 4 * DS
    V_R = math.pi * (DS ** 2) * L_reactor
    eps_estimate = 0.5
    V_P = V_R * eps_estimate
    V_p = (4 / 3) * math.pi * (dSm ** 3)
    n = math.floor(V_P / V_p) * 1

    print(f"\n=== Reactor {i+1}/{num_reactors} | ratio={ratio}, k={k_param:.3f}, n={n} ===")

    # --- Rosin–Rammler (Weibull) radii, scale = 1, shape = k_param ---
    sizes = sample_rosin_ramm(n=n, k=k_param, scale=1.0)

    create_spheres(sizes, DS, L_reactor)
    create_cylinder(DS, L_reactor)

    scn = bpy.context.scene
    scn.frame_end = LF
    bpy.ops.ptcache.bake_all(bake=True)

    bpy.context.scene.frame_set(bpy.context.scene.frame_end)
    # delete cylinder before export of spheres
    if 'Cylinder' in bpy.data.objects:
        bpy.data.objects['Cylinder'].select_set(True)
        bpy.ops.object.delete()

    # Encode ratio and k into the file name.
    # Keep your previous integer tag, so behavior is consistent:
    tag_int = int(ratio * 10 + 1000000 * k_param)

    excel_path = export_to_excel(tag_int, address, bpy.data.objects)
    df = pd.read_excel(excel_path)
    porosity = calculate_porosity(df, DS, sizes)

    porosity_results.append({"Ratio": ratio, "k": k_param, "Porosity": porosity})

    export_to_dae(tag_int, export_address)

# Save porosity results to an Excel file
porosity_df = pd.DataFrame(porosity_results)
os.makedirs("C:\\datasetr2\\case1", exist_ok=True)
porosity_df.to_excel("C:\\datasetr2\\case1\\porosity1.xlsx", index=False)
print("Porosity data saved to C:\\datasetr2\\case1\\porosity1.xlsx")
