# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
Stage 6A (`rel19-token-ran-fsq-zu3`) — 60-Second (`1,440` Frames @ `24 fps`) `1920x1080`
Blender 5.2 Cycles RTX OptiX 3D Animation for `3GPP Rel-19 Token-RAN FSQ-20b`:
  - Act I   (0-10s) : Macro CAD sweep across the `14.80 GHz` 8-Port Upper-FR3 MIMO O-RU
                      (`20-mil` Rogers `RO4350B` + 7 grounded via fences) & `AUP-ZU3` FPGA.
  - Act II  (10-20s): Two 256-QAM Urban Canyon MU-MIMO UEs (`UE-1`, `UE-2`) illuminate the
                      8-port array with coupled multi-bounce FR3 wavefronts.
  - Act III (20-30s): Conventional `VQ-VAE` / `3GPP Type-I` bottleneck (crimson codebook
                      collapse cluster & heavy `224-bit` `BFP9` congestion).
  - Act IV  (30-40s): Live `AUP-ZU3` Division-Free Zero-BRAM `FSQ-20b` Tokenizer activates:
                      glowing 3D `4x4x4` Finite-Scalar-Quantization lattice lights up
                      uniformly (zero collapse, `20 bits/PRB`, `-91.07%` vs `BFP9`!).
  - Act V   (40-50s): Emerald `20-bit` discrete tokens stream across Split-7.2x optical
                      fronthaul into the 42U NVIDIA Aerial (`cuPHY` + ONNX GPU Rel-19
                      Neural CSI Decoder) O-DU Server Rack -> `256-QAM BLER -> 0.000`.
  - Act VI  (50-60s): Unobstructed grand crane pull-back uniting UEs, 4-Layer Exploded
                      `14.80 GHz` O-RU + `AUP-ZU3`, 3D `FSQ` Token Lattice, & NVIDIA Aerial O-DU.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
import mathutils

BLENDER_WORLD_DIR = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\5.2\datafiles\studiolights\world")


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=1440)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--single", type=int, default=0)
    return ap.parse_args(argv)


def configure_optix_gpu_only(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    prefs = bpy.context.preferences
    prefs.system.memory_cache_limit = 512
    cprefs = prefs.addons["cycles"].preferences
    cprefs.compute_device_type = "OPTIX"
    cprefs.get_devices()

    gpu_ok = False
    for dev in cprefs.devices:
        if dev.type == "OPTIX" and ("NVIDIA" in dev.name.upper() or "RTX" in dev.name.upper()):
            dev.use = True
            gpu_ok = True
            print(f"[Cycles-OptiX-60s] ENABLED GPU ONLY: {dev.name}", flush=True)
        else:
            dev.use = False
    if not gpu_ok:
        raise RuntimeError("NVIDIA OptiX GPU not detected!")

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 0
    scene.cycles.transparent_max_bounces = 1
    scene.cycles.use_auto_tile = False

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 10

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.14


def make_mat(name, color, *, roughness=0.30, metallic=0.0, coat=0.0, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def setup_hdri_world() -> None:
    world = bpy.data.worlds.new("TokenRAN_60s_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (0.011, 0.016, 0.026, 1.0)
    bg_cam.inputs["Strength"].default_value = 0.95

    bg_refl = nt.nodes.new("ShaderNodeBackground")
    bg_refl.inputs["Strength"].default_value = 1.40
    exr = BLENDER_WORLD_DIR / "studio.exr"
    if exr.exists():
        et = nt.nodes.new("ShaderNodeTexEnvironment")
        et.image = bpy.data.images.load(str(exr))
        nt.links.new(et.outputs["Color"], bg_refl.inputs["Color"])

    nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
    nt.links.new(bg_refl.outputs["Background"], mix_sh.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])

    for nm, loc, en, sz, col in [
        ("KeyLight",  (-2.6, -4.0, 4.4), 560.0, 3.2, (1.0, 0.98, 0.94)),
        ("FillLight", ( 3.8, -3.0, 3.8), 440.0, 3.2, (0.86, 0.95, 1.0)),
        ("RimLight",  ( 0.2,  3.2, 4.0), 420.0, 2.8, (0.80, 0.98, 0.90)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=loc)
        lt = bpy.context.active_object
        lt.name = nm
        lt.data.energy = en
        lt.data.size = sz
        lt.data.color = col
        dv = mathutils.Vector((0.2, 0.0, 0.7)) - mathutils.Vector(loc)
        lt.rotation_euler = dv.to_track_quat("-Z", "Y").to_euler()


def add_box(name, loc, dims, mat, *, parent=None, bevel=0.004, rot=(0.0, 0.0, 0.0)):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if bevel > 0.0:
        b = o.modifiers.new(name="Bevel", type="BEVEL")
        b.width = bevel
        b.segments = 2
        b.limit_method = "ANGLE"
    if parent is not None:
        o.parent = parent
    return o


def add_cyl(name, loc, r, d, mat, *, rot=(0.0, 0.0, 0.0), parent=None, verts=24):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=d, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    for p in o.data.polygons:
        p.use_smooth = True
    if parent is not None:
        o.parent = parent
    return o


def smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def build_animated_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 1440
    setup_hdri_world()

    m_floor   = make_mat("BenchFloor", (0.020, 0.025, 0.034, 1.0), roughness=0.22, metallic=0.72, coat=0.32)
    m_slate   = make_mat("TitaniumSlate", (0.14, 0.17, 0.21, 1.0), roughness=0.25, metallic=0.92)
    m_alu     = make_mat("Alu", (0.71, 0.75, 0.79, 1.0), roughness=0.18, metallic=0.96)
    m_copper  = make_mat("Copper", (0.91, 0.47, 0.20, 1.0), roughness=0.18, metallic=0.98)
    m_gold    = make_mat("Gold", (0.99, 0.78, 0.20, 1.0), roughness=0.13, metallic=0.99)
    m_rogers  = make_mat("RO4350B", (0.87, 0.85, 0.79, 1.0), roughness=0.30)
    m_pcb_zu3 = make_mat("ZU3Teal", (0.015, 0.14, 0.16, 1.0), roughness=0.22, coat=0.42)
    m_alumina = make_mat("Alumina", (0.90, 0.89, 0.86, 1.0), roughness=0.24)
    m_rack    = make_mat("AerialRack", (0.05, 0.07, 0.10, 1.0), roughness=0.27, metallic=0.80)
    m_nv_grn  = make_mat("NVGreen", (0.46, 0.73, 0.0, 1.0), roughness=0.20, emission=(0.46, 0.73, 0.0, 1.0), emission_strength=4.5)

    # Dynamic animated shaders
    m_ue1     = make_mat("UE1Wave", (0.12, 0.86, 1.0, 1.0), roughness=0.18, emission=(0.12, 0.86, 1.0, 1.0), emission_strength=1.4)
    m_ue2     = make_mat("UE2Wave", (1.0, 0.76, 0.18, 1.0), roughness=0.18, emission=(1.0, 0.76, 0.18, 1.0), emission_strength=1.4)
    m_vq_col  = make_mat("VQCollapse", (1.0, 0.16, 0.12, 1.0), roughness=0.18, emission=(1.0, 0.16, 0.12, 1.0), emission_strength=0.1)
    m_fsq_lat = make_mat("FSQLattice", (0.08, 0.96, 0.66, 1.0), roughness=0.16, emission=(0.08, 0.96, 0.66, 1.0), emission_strength=0.4)
    m_fiber   = make_mat("TokenFiber", (0.08, 0.96, 0.66, 1.0), roughness=0.16, emission=(0.08, 0.96, 0.66, 1.0), emission_strength=1.6)

    add_box("StudioFloor", (0.3, 0.0, -0.04), (18.0, 14.0, 0.08), m_floor, bevel=0.0)
    for gi in range(-6, 7):
        add_box(f"GridLine_{gi}", (gi * 0.85, 0.0, 0.001), (0.008, 11.0, 0.002), m_slate, bevel=0.0)

    # 1. LEFT: 4-Layer Staircased Exploded 8-Port 14.80 GHz Token-RAN O-RU + Live AUP-ZU3 FSQ-20b FPGA
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-1.05, 0.25, 0.74), rotation=(math.radians(8.0), 0.0, math.radians(10.0)))
    oru = bpy.context.active_object
    oru.name = "TokenRAN_8Port_ORU"

    layers = {"chassis": (0.48, 0.34), "fpga": (0.16, 0.11), "rf": (-0.16, -0.11), "array": (-0.48, -0.34)}
    for px in (-0.54, 0.54):
        add_cyl(f"Pillar_{px}", (px, 0.48, -0.18), 0.042, 1.04, m_slate, parent=oru)

    yc, zc = layers["chassis"]
    add_box("ORU_Chassis", (0.0, yc, zc), (1.56, 0.10, 0.52), m_slate, parent=oru, bevel=0.015)
    for fi in range(-16, 17):
        add_box(f"ORU_Fin_{fi}", (fi * 0.042, yc + 0.09, zc), (0.010, 0.09, 0.48), m_alu if fi % 2 == 0 else m_slate, parent=oru, bevel=0.002)

    yf, zf = layers["fpga"]
    add_box("ZU3_Frame", (0.0, yf + 0.010, zf), (1.48, 0.012, 0.44), m_alu, parent=oru, bevel=0.004)
    add_box("ZU3_PCB",   (0.0, yf, zf), (1.44, 0.014, 0.40), m_pcb_zu3, parent=oru, bevel=0.003)
    add_box("ZU3_IHS",   (0.0, yf - 0.014, zf), (0.16, 0.010, 0.16), m_alu, parent=oru, bevel=0.002)
    for cfi in range(-7, 8):
        add_box(f"ZU3_CuFin_{cfi}", (cfi * 0.010, yf - 0.032, zf + 0.04), (0.003, 0.024, 0.075), m_copper, parent=oru, bevel=0.0005)
    for dx in (-0.48, -0.26, 0.26, 0.48):
        add_box(f"ZU3_IC_{dx}", (dx, yf - 0.012, zf), (0.08, 0.010, 0.08), m_slate, parent=oru, bevel=0.002)

    yr, zr = layers["rf"]
    add_box("RF_Tray", (0.0, yr, zr), (1.48, 0.022, 0.42), m_alu, parent=oru, bevel=0.005)
    add_box("RF_Sub",  (0.0, yr - 0.014, zr), (1.42, 0.008, 0.37), m_rogers, parent=oru, bevel=0.002)
    pxs = [-0.56 + i * 0.160 for i in range(8)]
    for m, px in enumerate(pxs):
        add_box(f"RF_Cav_{m}", (px - 0.078, yr - 0.022, zr), (0.009, 0.018, 0.32), m_alu, parent=oru, bevel=0.001)
        add_box(f"RF_FEM_{m}", (px, yr - 0.020, zr - 0.05), (0.072, 0.008, 0.052), m_alumina, parent=oru, bevel=0.001)
        for fp_i in (-1, 0, 1):
            add_box(f"RF_Flt_{m}_{fp_i}", (px + fp_i * 0.016, yr - 0.019, zr + 0.035), (0.007, 0.002, 0.068), m_gold, parent=oru, bevel=0.0003)

    ya, za = layers["array"]
    add_box("Arr_Frame", (0.0, ya + 0.010, za), (1.48, 0.012, 0.42), m_alu, parent=oru, bevel=0.004)
    add_box("Arr_Sub",   (0.0, ya, za), (1.42, 0.010, 0.37), m_rogers, parent=oru, bevel=0.002)
    for m, px in enumerate(pxs):
        add_box(f"Patch14p8_{m}", (px, ya - 0.007, za), (0.092, 0.004, 0.112), m_copper, parent=oru, bevel=0.001)
        add_cyl(f"Feed14p8_{m}",  (px, ya - 0.009, za + 0.030), 0.006, 0.008, m_gold, rot=(math.radians(90.0), 0.0, 0.0), parent=oru, verts=14)
        if m < 7:
            add_box(f"Fence_{m}", (0.5 * (pxs[m] + pxs[m + 1]), ya - 0.006, za), (0.006, 0.002, 0.22), m_gold, parent=oru, bevel=0.0003)

    # 2. FOREGROUND: Two 256-QAM Urban MU-MIMO UE Terminals + Multi-Path Wavefront Rings
    for ui, (ux, uy, wmat, yaw) in enumerate([(-1.75, -1.65, m_ue1, -24.0), (-0.25, -1.75, m_ue2, 18.0)]):
        ue = add_box(f"UE_Term_{ui}", (ux, uy, 0.18), (0.24, 0.16, 0.34), m_slate, bevel=0.01, rot=(0.0, 0.0, math.radians(yaw)))
        add_box(f"UE_Patch_{ui}", (0.0, 0.085, 0.05), (0.11, 0.005, 0.11), m_copper, parent=ue, bevel=0.001)
        for wi, t_w in enumerate([0.24, 0.50, 0.76]):
            pw = mathutils.Vector((ux, uy + 0.12, 0.26)).lerp(mathutils.Vector((-1.05 + (ui - 0.5) * 0.45, -0.25, 0.42)), t_w)
            bpy.ops.mesh.primitive_torus_add(
                major_radius=0.10 + wi * 0.065,
                minor_radius=0.005,
                major_segments=32,
                minor_segments=8,
                location=pw,
                rotation=(math.radians(82.0), 0.0, math.radians(yaw)),
            )
            rw = bpy.context.active_object
            rw.data.materials.append(wmat)

    # 3. CENTER HOLOGRAPHIC STAGE: 3D Finite-Scalar-Quantization (`FSQ-20b`) Lattice Cube (`4x4x3` Uniform Grid)
    #    vs Crimson Collapsed VQ-VAE Cluster Sphere!
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.55, -0.10, 0.88))
    fsq_hub = bpy.context.active_object
    fsq_hub.name = "FSQ20_Lattice_Hub"
    for ix in range(4):
        for iy in range(3):
            for iz in range(3):
                gx = (ix - 1.5) * 0.14
                gy = (iy - 1.0) * 0.14
                gz = (iz - 1.0) * 0.14
                bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.022, location=(gx, gy, gz))
                nd = bpy.context.active_object
                nd.data.materials.append(m_fsq_lat)
                nd.parent = fsq_hub

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.13, location=(0.55, -0.10, 0.88))
    vq_blob = bpy.context.active_object
    vq_blob.name = "VQVAE_Collapse_Blob"
    vq_blob.data.materials.append(m_vq_col)

    # Dual Split-7.2x 20-bit/PRB Optical Fronthaul Conduits from AUP-ZU3 to NVIDIA Aerial O-DU Rack
    for fi, fz in enumerate([0.68, 0.82]):
        p_a = mathutils.Vector((-0.25, 0.35, fz))
        p_b = mathutils.Vector((1.65, 0.35, fz + 0.08))
        dv = p_b - p_a
        add_cyl(f"Split72x_Fiber_{fi}", (p_a + p_b) * 0.5, 0.011, dv.length, m_fiber, rot=dv.to_track_quat("Z", "Y").to_euler(), verts=16)

    # 4. RIGHT: 42U NVIDIA Aerial (`cuPHY` + ONNX GPU Rel-19 Neural CSI Decoder) O-DU Server Rack
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(2.10, 0.42, 0.0), rotation=(0.0, 0.0, math.radians(-18.0)))
    rack = bpy.context.active_object
    rack.name = "NVIDIA_Aerial_ODU_Rack"
    add_box("RackBody", (0.0, 0.0, 0.92), (0.94, 0.92, 1.84), m_rack, parent=rack, bevel=0.014)
    for si in range(5):
        sz = 0.28 + si * 0.30
        add_box(f"MGX_Node_{si}", (0.0, -0.44, sz), (0.80, 0.09, 0.21), m_slate, parent=rack, bevel=0.004)
        add_box(f"NV_Bar_{si}",   (0.0, -0.492, sz + 0.068), (0.72, 0.008, 0.014), m_nv_grn, parent=rack, bevel=0.001)

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-0.2, 0.0, 0.68))
    aim = bpy.context.active_object
    aim.name = "CamTarget"

    bpy.ops.object.camera_add(location=(-1.2, -3.8, 1.15))
    cam = bpy.context.active_object
    cam.name = "ShowcaseCam"
    scene.camera = cam
    cam.data.lens = 36.0
    trk = cam.constraints.new(type="TRACK_TO")
    trk.target = aim
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    bsdf_vq  = m_vq_col.node_tree.nodes.get("Principled BSDF")
    bsdf_fsq = m_fsq_lat.node_tree.nodes.get("Principled BSDF")
    bsdf_fib = m_fiber.node_tree.nodes.get("Principled BSDF")

    for fr in range(1, 1441, 12):
        if fr > 1440:
            fr = 1440

        if fr <= 240:  # Act I: Macro sweep across 14.80 GHz 8-port array & AUP-ZU3 FSQ-20b board
            u = smoothstep((fr - 1) / 239.0)
            cam.location = (-1.85 + 1.15 * u, -2.15 - 0.20 * u, 0.72 + 0.32 * u)
            aim.location = (-1.05, 0.05, 0.64)
            vq_sc, vq_em = 0.01, 0.05
            fsq_sc, fsq_em, fib_em = 0.25, 0.35, 0.8
        elif fr <= 480:  # Act II: 2-User 256-QAM 14.80 GHz coupled FR3 MIMO wavefronts
            u = smoothstep((fr - 241) / 239.0)
            cam.location = (-1.65 + 0.85 * u, -3.35 + 0.25 * u, 1.35 + 0.25 * u)
            aim.location = (-1.00, -0.55, 0.52)
            vq_sc, vq_em = 0.02, 0.1
            fsq_sc, fsq_em, fib_em = 0.45, 0.7, 1.1
        elif fr <= 720:  # Act III: Conventional VQ-VAE codebook collapse & BFP9 224-bit bottleneck
            u = smoothstep((fr - 481) / 239.0)
            cam.location = (-0.25 + 0.75 * u, -2.55 + 0.15 * u, 1.18)
            aim.location = (0.35, -0.05, 0.82)
            vq_sc = 1.05 + 0.18 * math.sin(u * math.pi * 4.0)
            vq_em = 5.4
            fsq_sc, fsq_em, fib_em = 0.35, 0.15, 0.4
        elif fr <= 960:  # Act IV: AUP-ZU3 Zero-BRAM FSQ-20b activates -> 100% uniform 3D FSQ lattice!
            u = smoothstep((fr - 721) / 239.0)
            cam.location = (0.35 - 0.55 * u, -2.25 - 0.20 * u, 1.14 + 0.12 * u)
            aim.location = (0.25 - 0.25 * u, 0.0, 0.82)
            c_u = smoothstep((fr - 760) / 70.0)
            vq_sc = max(0.01, 1.0 * (1.0 - c_u))
            vq_em = 5.4 * (1.0 - 0.98 * c_u)
            fsq_sc = 0.45 + 0.65 * c_u
            fsq_em = 0.3 + 4.5 * c_u
            fib_em = 0.6 + 4.2 * c_u
        elif fr <= 1200:  # Act V: 20-bit tokens stream into NVIDIA Aerial O-DU ONNX GPU Decoder
            u = smoothstep((fr - 961) / 239.0)
            cam.location = (0.45 + 1.05 * u, -2.75 + 0.15 * u, 1.25 + 0.15 * u)
            aim.location = (1.15 + 0.55 * u, 0.22, 0.88)
            vq_sc, vq_em = 0.01, 0.05
            fsq_sc, fsq_em, fib_em = 1.08, 4.4, 4.8
        else:  # Act VI: Grand crane pull-back uniting UEs, 8-Port O-RU + ZU3, FSQ Lattice, & NVIDIA Aerial O-DU
            u = smoothstep((fr - 1201) / 239.0)
            cam.location = (0.25 - 0.20 * u, -3.65 - 1.15 * u, 1.55 + 0.75 * u)
            aim.location = (0.35, -0.05, 0.74)
            vq_sc, vq_em = 0.01, 0.05
            fsq_sc, fsq_em, fib_em = 1.05, 4.0, 4.2

        fsq_hub.rotation_euler = (0.0, 0.0, math.radians((fr - 1) * 0.35))
        fsq_hub.scale = (fsq_sc, fsq_sc, fsq_sc)
        fsq_hub.keyframe_insert(data_path="rotation_euler", frame=fr)
        fsq_hub.keyframe_insert(data_path="scale", frame=fr)

        vq_blob.scale = (vq_sc, vq_sc, vq_sc)
        vq_blob.keyframe_insert(data_path="scale", frame=fr)

        cam.keyframe_insert(data_path="location", frame=fr)
        aim.keyframe_insert(data_path="location", frame=fr)

        bsdf_vq.inputs["Emission Strength"].default_value = vq_em
        bsdf_vq.inputs["Emission Strength"].keyframe_insert(data_path="default_value", frame=fr)
        bsdf_fsq.inputs["Emission Strength"].default_value = fsq_em
        bsdf_fsq.inputs["Emission Strength"].keyframe_insert(data_path="default_value", frame=fr)
        bsdf_fib.inputs["Emission Strength"].default_value = fib_em
        bsdf_fib.inputs["Emission Strength"].keyframe_insert(data_path="default_value", frame=fr)


def main() -> None:
    args = parse_args()
    build_animated_scene()
    configure_optix_gpu_only(args.samples)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene

    if args.single > 0:
        scene.frame_set(args.single)
        scene.render.filepath = str(out_dir / f"diag_frame_{args.single:04d}.png")
        bpy.ops.render.render(write_still=True)
        return

    for fr in range(args.start, args.end + 1):
        out_p = out_dir / f"frame_{fr:04d}.png"
        if out_p.exists():
            continue
        scene.frame_set(fr)
        scene.render.filepath = str(out_p)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
