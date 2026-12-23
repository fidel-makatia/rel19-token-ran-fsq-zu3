# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
Hyper-Photorealistic 1920x1080 Blender 5.2 Cycles RTX OptiX 3D Hardware Product Render
for `rel19-token-ran-fsq-zu3` (`3GPP Rel-19 Token-RAN FSQ-20b`):
  - Side-by-side Assembled + 4-Layer Staircased Exploded CAD view of the `14.80 GHz`
    Upper-FR3 / Ku-Band 8-Port MIMO Base-Station Radio Unit & Zero-BRAM `FSQ-20b` Tokenizer:
      1. Front Layer: 8-Port (`P1..P8`) `14.80 GHz` Rogers `RO4350B` (`20-mil`) Microstrip
         MIMO Sub-Array (`d = 10.0 mm = 0.494 * lambda_0`) with 7 Grounded Via Fences.
      2. Middle Ku-FR3 RF Layer: 8-Channel CNC Aluminum RF Cavity Tray with Alumina/Copper
         Front-End Modules, 5-Finger Gold Interdigital Filters, & Gold SMP Blind-Mate Ports.
      3. Digital `FSQ-20b` Layer: Real Digital `AUP-ZU3` (`AMD Zynq UltraScale+ XCZU3EG`)
         Division-Free, Zero-BRAM 20-Bit/PRB Tokenizer Board + Dual `SFP28` Optical Fronthaul.
      4. Rear Enclosure: Anodized Titanium-Slate CNC Finned 6G O-RU Heatsink Chassis.
  - Strictly NVIDIA GeForce RTX 4070 `OPTIX` GPU-only (`CPU` disabled, `memory_cache_limit = 512`).
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import bpy
import mathutils

BLENDER_WORLD_DIR = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\5.2\datafiles\studiolights\world")


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--samples", type=int, default=384)
    ap.add_argument("--freq-ghz", type=float, default=14.80)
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
            print(f"[Cycles-OptiX] GPU ENABLED: {dev.name}", flush=True)
        else:
            dev.use = False
    if not gpu_ok:
        raise RuntimeError("NVIDIA OptiX GPU not detected — refusing CPU fallback.")

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 6
    scene.cycles.use_auto_tile = False

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.14


def make_pbr_mat(
    name: str,
    color: tuple[float, float, float, float],
    *,
    roughness: float = 0.30,
    metallic: float = 0.0,
    coat: float = 0.0,
    emission: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
    noise_scale: float = 0.0,
    noise_stretch: tuple[float, float, float] = (1.0, 1.0, 1.0),
    bump_dist: float = 0.0005,
):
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
    if emission is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    if noise_scale > 0.0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = noise_stretch
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = noise_scale
        ns.inputs["Detail"].default_value = 8.0
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = 0.18
        bmp.inputs["Distance"].default_value = bump_dist
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], ns.inputs["Vector"])
        nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def setup_hdri_studio() -> None:
    world = bpy.data.worlds.new("TokenRAN_Studio")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (0.011, 0.017, 0.026, 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0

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
        ("KeyLight",  (-2.8, -3.4, 3.8), 420.0, 2.8, (1.0, 0.98, 0.95)),
        ("FillLight", ( 3.4, -2.6, 2.8), 260.0, 3.2, (0.86, 0.95, 1.0)),
        ("RimLight",  ( 0.4,  3.2, 3.6), 340.0, 2.5, (0.80, 0.96, 0.90)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=loc)
        lt = bpy.context.active_object
        lt.name = nm
        lt.data.energy = en
        lt.data.size = sz
        lt.data.color = col
        dv = mathutils.Vector((0.1, 0.1, 0.65)) - mathutils.Vector(loc)
        lt.rotation_euler = dv.to_track_quat("-Z", "Y").to_euler()


def add_box(name, loc, dims, mat, *, parent=None, bevel=0.003, bevel_segs=3):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if bevel > 0.0:
        b = o.modifiers.new(name="Bevel", type="BEVEL")
        b.width = bevel
        b.segments = bevel_segs
        b.limit_method = "ANGLE"
    if parent is not None:
        o.parent = parent
    return o


def add_cyl(name, loc, r, d, mat, *, rot=(0.0, 0.0, 0.0), parent=None, verts=28, bevel=0.0):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=d, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    for p in o.data.polygons:
        p.use_smooth = True
    if bevel > 0.0:
        b = o.modifiers.new(name="Bevel", type="BEVEL")
        b.width = bevel
        b.segments = 2
    if parent is not None:
        o.parent = parent
    return o


def instance_obj(proto, name, loc, *, rot=None, parent=None):
    o = proto.copy()
    o.name = name
    o.location = loc
    if rot is not None:
        o.rotation_euler = rot
    bpy.context.collection.objects.link(o)
    if parent is not None:
        o.parent = parent
    return o


def add_3d_text(name, body, loc, size, extrude, mat, *, parent=None):
    bpy.ops.object.text_add(location=loc, rotation=(math.radians(90.0), 0.0, 0.0))
    t = bpy.context.active_object
    t.name = name
    t.data.body = body
    t.data.size = size
    t.data.extrude = extrude
    t.data.align_x = "CENTER"
    t.data.align_y = "CENTER"
    t.data.materials.append(mat)
    if parent is not None:
        t.parent = parent
    return t


def build_scene(freq_ghz: float) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_hdri_studio()

    m_bench   = make_pbr_mat("OpticalBench", (0.018, 0.022, 0.030, 1.0), roughness=0.23, metallic=0.85, noise_scale=90.0, noise_stretch=(8.0, 1.0, 1.0), bump_dist=0.0003)
    m_slate   = make_pbr_mat("TitaniumSlate", (0.15, 0.18, 0.22, 1.0), roughness=0.25, metallic=0.92, noise_scale=220.0, bump_dist=0.0004)
    m_alu     = make_pbr_mat("BrushedAlu", (0.71, 0.75, 0.79, 1.0), roughness=0.18, metallic=0.96, noise_scale=160.0, noise_stretch=(24.0, 1.0, 2.0), bump_dist=0.0004)
    m_nv_acc  = make_pbr_mat("EmeraldTrim", (0.06, 0.76, 0.48, 1.0), roughness=0.21, metallic=0.40, coat=0.45)
    m_steel   = make_pbr_mat("Stainless", (0.83, 0.85, 0.88, 1.0), roughness=0.14, metallic=0.98)
    m_copper  = make_pbr_mat("Copper", (0.91, 0.47, 0.20, 1.0), roughness=0.17, metallic=0.98, noise_scale=170.0, noise_stretch=(20.0, 1.0, 1.0), bump_dist=0.0003)
    m_gold    = make_pbr_mat("HardGold", (0.99, 0.78, 0.20, 1.0), roughness=0.12, metallic=0.99)
    m_rogers  = make_pbr_mat("RO4350B_20mil", (0.87, 0.85, 0.79, 1.0), roughness=0.30, noise_scale=260.0, bump_dist=0.0003)
    m_pcb_zu3 = make_pbr_mat("ZU3_TealPCB", (0.015, 0.14, 0.16, 1.0), roughness=0.22, metallic=0.08, coat=0.46, noise_scale=220.0, bump_dist=0.00025)
    m_alumina = make_pbr_mat("AluminaLid", (0.91, 0.90, 0.87, 1.0), roughness=0.24)
    m_ihs     = make_pbr_mat("NickelIHS", (0.70, 0.73, 0.77, 1.0), roughness=0.18, metallic=0.96)
    m_epoxy   = make_pbr_mat("EpoxyIC", (0.035, 0.038, 0.043, 1.0), roughness=0.36, noise_scale=320.0, bump_dist=0.0003)
    m_mlcc    = make_pbr_mat("MLCC", (0.50, 0.32, 0.16, 1.0), roughness=0.32)
    m_fiber   = make_pbr_mat("OpticalFiber20b", (0.08, 0.96, 0.68, 1.0), roughness=0.16, emission=(0.08, 0.96, 0.68, 1.0), emission_strength=4.6)

    add_box("Bench", (0.0, 0.4, -0.04), (12.0, 10.0, 0.08), m_bench, bevel=0.0)

    p_screw = add_cyl("P_Screw", (0.0, 0.0, -5.0), 0.010, 0.014, m_steel, rot=(math.radians(90.0), 0.0, 0.0), verts=20, bevel=0.001)
    p_nut   = add_cyl("P_Nut",   (0.1, 0.0, -5.0), 0.016, 0.015, m_steel, rot=(math.radians(90.0), 0.0, 0.0), verts=6, bevel=0.0012)
    p_mlcc  = add_box("P_MLCC",  (0.2, 0.0, -5.0), (0.012, 0.007, 0.007), m_mlcc, bevel=0.001, bevel_segs=2)
    p_via   = add_cyl("P_Via",   (0.3, 0.0, -5.0), 0.0040, 0.016, m_gold, rot=(math.radians(90.0), 0.0, 0.0), verts=14, bevel=0.0004)

    # =========================================================================
    # LEFT UNIT: Assembled 8-Port 14.80 GHz Ku-FR3 Token-RAN O-RU
    # =========================================================================
    bpy.ops.object.empty_add(
        type="PLAIN_AXES",
        location=(-1.44, 0.22, 0.56),
        rotation=(math.radians(10.0), 0.0, math.radians(19.0)),
    )
    asm = bpy.context.active_object
    asm.name = "Assembled_TokenRAN_8Port_ORU"

    add_cyl("Asm_Mast",   (0.0, 0.14, -0.32), 0.055, 0.56, m_slate, parent=asm, verts=36)
    add_cyl("Asm_Flange", (0.0, 0.14, -0.59), 0.17,  0.028, m_alu, parent=asm, verts=36)
    add_box("Asm_Body",   (0.0, 0.06, 0.0), (1.32, 0.13, 0.48), m_slate, parent=asm, bevel=0.018, bevel_segs=4)
    add_box("Asm_TrimT",  (0.0, -0.006, 0.232), (1.28, 0.024, 0.016), m_nv_acc, parent=asm, bevel=0.004)
    add_box("Asm_TrimB",  (0.0, -0.006, -0.232), (1.28, 0.024, 0.016), m_nv_acc, parent=asm, bevel=0.004)
    add_box("Asm_Bezel",  (0.0, -0.014, 0.0), (1.26, 0.022, 0.42), m_alu, parent=asm, bevel=0.006)
    add_box("Asm_RO4350B",(0.0, -0.027, 0.0), (1.18, 0.010, 0.35), m_rogers, parent=asm, bevel=0.002)

    asm_xs = [-0.4725 + i * 0.135 for i in range(8)]
    for am, ax in enumerate(asm_xs):
        add_box(f"Asm_Patch_{am}", (ax, -0.034, 0.0), (0.082, 0.004, 0.100), m_copper, parent=asm, bevel=0.0008)
        add_cyl(f"Asm_Feed_{am}",  (ax, -0.036, 0.024), 0.005, 0.007, m_gold, rot=(math.radians(90.0), 0.0, 0.0), parent=asm, verts=16)
        if am < 7:
            fx = 0.5 * (asm_xs[am] + asm_xs[am + 1])
            add_box(f"Asm_Fence_{am}", (fx, -0.033, 0.0), (0.006, 0.002, 0.22), m_gold, parent=asm, bevel=0.0003)

    for ali in range(5):
        add_box(f"Asm_LED_{ali}", (-0.53 + ali * 0.028, -0.027, 0.19), (0.013, 0.008, 0.012), m_fiber, parent=asm, bevel=0.001)

    # =========================================================================
    # RIGHT UNIT: 4-Layer Staircased Exploded 8-Port Token-RAN FSQ-20b O-RU
    # =========================================================================
    bpy.ops.object.empty_add(
        type="PLAIN_AXES",
        location=(0.68, 0.24, 0.80),
        rotation=(math.radians(13.0), 0.0, math.radians(-19.0)),
    )
    root = bpy.context.active_object
    root.name = "TokenRAN_FSQ20_Exploded_ORU"

    layers = {
        "chassis": ( 0.56,  0.42),
        "fpga":    ( 0.18,  0.14),
        "rf_ku":   (-0.20, -0.14),
        "array":   (-0.58, -0.42),
    }

    for px in (-0.62, 0.62):
        add_cyl(f"BenchPillar_{px}", (px, 0.56, -0.20), 0.046, 1.16, m_slate, parent=root, verts=36)
        add_cyl(f"BenchFoot_{px}",   (px, 0.56, -0.77), 0.11,  0.025, m_alu, parent=root, verts=36)

    p_front = mathutils.Vector((0.0, layers["array"][0] - 0.03, layers["array"][1]))
    p_back  = mathutils.Vector((0.0, layers["chassis"][0], layers["chassis"][1]))
    rod_vec = p_back - p_front
    rod_len = rod_vec.length
    rod_rot = rod_vec.to_track_quat("Z", "Y").to_euler()
    rod_mid = (p_front + p_back) * 0.5
    for rx, rz_off in [(-0.86, 0.24), (0.86, 0.24), (-0.86, -0.24), (0.86, -0.24)]:
        add_cyl(f"StairRod_{rx}_{rz_off}", (rx, rod_mid.y, rod_mid.z + rz_off), 0.0075, rod_len + 0.06, m_steel, rot=rod_rot, parent=root, verts=24)
        instance_obj(p_nut, f"RodNut_{rx}_{rz_off}", (rx, p_front.y, p_front.z + rz_off), rot=rod_rot, parent=root)

    # LAYER 4: Finned Titanium-Slate CNC Heatsink Enclosure
    yc, zc = layers["chassis"]
    add_box("Chassis_Body",   (0.0, yc, zc), (1.84, 0.11, 0.58), m_slate, parent=root, bevel=0.018, bevel_segs=4)
    add_box("Chassis_Flange", (0.0, yc - 0.058, zc), (1.80, 0.016, 0.54), m_alu, parent=root, bevel=0.005)
    add_box("Emerald_Stripe", (0.0, yc - 0.064, zc + 0.255), (1.76, 0.008, 0.020), m_nv_acc, parent=root, bevel=0.003)
    for fi in range(-21, 22):
        add_box(f"Fin_{fi}", (fi * 0.040, yc + 0.11, zc), (0.011, 0.11, 0.54), m_slate if fi % 2 == 0 else m_alu, parent=root, bevel=0.002)
    for sx in [round(-0.80 + i * 0.20, 3) for i in range(9)]:
        instance_obj(p_screw, f"ChScrewB_{sx}", (sx, yc - 0.068, zc - 0.25), parent=root)

    # LAYER 3: Real Digital AUP-ZU3 (`XCZU3EG`) Zero-BRAM FSQ-20b Tokenizer Board + Dual SFP28
    yf, zf = layers["fpga"]
    add_box("ZU3_Frame", (0.0, yf + 0.012, zf), (1.72, 0.014, 0.50), m_alu, parent=root, bevel=0.004)
    add_box("ZU3_PCB",   (0.0, yf, zf), (1.68, 0.016, 0.46), m_pcb_zu3, parent=root, bevel=0.003)
    for gx, gz_off, sx, sz in [(0.0, 0.218, 1.64, 0.012), (0.0, -0.218, 1.64, 0.012), (-0.825, 0.0, 0.012, 0.44), (0.825, 0.0, 0.012, 0.44)]:
        add_box(f"ZU3_GoldRim_{gx}_{gz_off}", (gx, yf - 0.0085, zf + gz_off), (sx, 0.002, sz), m_gold, parent=root, bevel=0.0004)

    add_box("XCZU3EG_IHS", (0.0, yf - 0.018, zf), (0.19, 0.012, 0.19), m_ihs, parent=root, bevel=0.003)
    add_3d_text("XCZU3EG_Label", "AMD ZYNQ ULTRASCALE+\nXCZU3EG  ·  FSQ-20b (0 BRAM)", (0.0, yf - 0.025, zf - 0.038), 0.0155, 0.0006, m_slate, parent=root)
    add_box("CuBase", (0.0, yf - 0.027, zf + 0.052), (0.20, 0.006, 0.092), m_copper, parent=root, bevel=0.0015)
    for cfi in range(-9, 10):
        add_box(f"CuFin_{cfi}", (cfi * 0.010, yf - 0.043, zf + 0.052), (0.003, 0.028, 0.088), m_copper, parent=root, bevel=0.0005)

    for di, (dx, dz_off) in enumerate([(-0.24, 0.08), (-0.24, -0.07), (0.24, 0.08), (0.24, -0.07)]):
        add_box(f"LPDDR4_{di}", (dx, yf - 0.014, zf + dz_off), (0.09, 0.010, 0.11), m_epoxy, parent=root, bevel=0.0018)
    for ch_i, cx in enumerate([-0.64, -0.45, 0.45, 0.64]):
        add_box(f"Ku_ADC_DAC_{ch_i}", (cx, yf - 0.014, zf + 0.04), (0.090, 0.010, 0.090), m_epoxy, parent=root, bevel=0.0018)

    # Dual SFP28 25G Split-7.2x Token-RAN Optical Cages on right edge
    for si, sz_o in enumerate([-0.10, 0.10]):
        add_box(f"SFP28_Cage_{si}", (0.76, yf - 0.020, zf + sz_o), (0.14, 0.024, 0.068), m_steel, parent=root, bevel=0.002)
        add_cyl(f"Fiber20b_{si}", (0.92, yf - 0.020, zf + sz_o), 0.009, 0.24, m_fiber, rot=(0.0, math.radians(90.0), 0.0), parent=root, verts=20)

    rng = random.Random(202619)
    for ci in range(110):
        cx = rng.uniform(-0.74, 0.68)
        cz = zf + rng.uniform(-0.18, 0.18)
        if abs(cx) > 0.15 or abs(cz - zf) > 0.13:
            instance_obj(p_mlcc, f"ZU3_Cap_{ci}", (cx, yf - 0.010, cz), parent=root)

    # LAYER 2: 8-Channel Ku-Band (14.80 GHz) CNC RF Transceiver Tray
    yr, zr = layers["rf_ku"]
    add_box("RF_Ku_Billet",    (0.0, yr, zr), (1.72, 0.028, 0.48), m_alu, parent=root, bevel=0.006)
    add_box("RF_Ku_Substrate", (0.0, yr - 0.017, zr), (1.66, 0.008, 0.42), m_rogers, parent=root, bevel=0.002)

    port_xs = [-0.665 + i * 0.190 for i in range(8)]
    for m, px in enumerate(port_xs):
        add_box(f"CavWall_{m}", (px - 0.092, yr - 0.028, zr), (0.010, 0.022, 0.36), m_alu, parent=root, bevel=0.0015)
        if m == 7:
            add_box("CavWall_End", (px + 0.092, yr - 0.028, zr), (0.010, 0.022, 0.36), m_alu, parent=root, bevel=0.0015)
        add_box(f"FEM_Flange_{m}", (px, yr - 0.024, zr - 0.07), (0.095, 0.007, 0.062), m_copper, parent=root, bevel=0.0015)
        add_box(f"FEM_Lid_{m}",    (px, yr - 0.031, zr - 0.07), (0.068, 0.009, 0.052), m_alumina, parent=root, bevel=0.0015)
        for fp_i in range(-2, 3):
            add_box(f"Ku_Filt_{m}_{fp_i}", (px + fp_i * 0.016, yr - 0.022, zr + 0.03), (0.008, 0.0025, 0.076), m_gold, parent=root, bevel=0.0003)
        add_cyl(f"SMP_Port_{m}", (px, yr - 0.052, zr + 0.13), 0.013, 0.060, m_gold, rot=(math.radians(90.0), 0.0, 0.0), parent=root, verts=22)

    # LAYER 1 (Front-Bottom): 8-Port (`P1..P8`) 14.80 GHz MIMO Sub-Array on 20-mil Rogers RO4350B
    ya, za = layers["array"]
    add_box("Array_Frame",     (0.0, ya + 0.012, za), (1.72, 0.014, 0.48), m_alu, parent=root, bevel=0.005)
    add_box("Emerald_Bezel_T", (0.0, ya - 0.002, za + 0.232), (1.70, 0.018, 0.014), m_nv_acc, parent=root, bevel=0.003)
    add_box("RO4350B_14p8G",   (0.0, ya, za), (1.66, 0.012, 0.42), m_rogers, parent=root, bevel=0.0025)
    for gx, gz_off, sx, sz in [(0.0, 0.195, 1.62, 0.015), (0.0, -0.195, 1.62, 0.015), (-0.812, 0.0, 0.015, 0.40), (0.812, 0.0, 0.015, 0.40)]:
        add_box(f"Arr_CuGuard_{gx}_{gz_off}", (gx, ya - 0.0072, za + gz_off), (sx, 0.002, sz), m_copper, parent=root, bevel=0.0004)

    vid = 0
    for vx in [round(-0.78 + i * 0.040, 4) for i in range(40)]:
        for vz in (za - 0.195, za + 0.195):
            instance_obj(p_via, f"ArrViaH_{vid}", (vx, ya, vz), parent=root)
            vid += 1

    for m, px in enumerate(port_xs):
        add_box(f"Patch14p8G_{m}", (px, ya - 0.0085, za + 0.005), (0.105, 0.004, 0.128), m_copper, parent=root, bevel=0.001)
        add_cyl(f"CoaxFeed_{m}",   (px, ya - 0.0105, za + 0.036), 0.0075, 0.008, m_gold, rot=(math.radians(90.0), 0.0, 0.0), parent=root, verts=18)
        add_3d_text(f"PortLbl_{m}", f"P{m+1}", (px, ya - 0.0085, za + 0.122), 0.021, 0.0006, m_gold, parent=root)
        if m < 7:
            fx = 0.5 * (port_xs[m] + port_xs[m + 1])
            for fv_z in (-0.09, -0.045, 0.0, 0.045, 0.09):
                instance_obj(p_via, f"FenceVia_{m}_{fv_z}", (fx, ya, za + fv_z), parent=root)

    add_3d_text(
        "Array_Silk",
        f"{freq_ghz:.2f} GHz 3GPP REL-19 TOKEN-RAN  ·  8-PORT FR3 MIMO  ·  FSQ-20b ZERO-BRAM TOKENIZER (-91.1% VS BFP9)",
        (0.0, ya - 0.0085, za - 0.162),
        0.0185,
        0.0006,
        m_gold,
        parent=root,
    )

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-0.18, 0.05, 0.68))
    foc = bpy.context.active_object
    foc.name = "FocusTarget"

    bpy.ops.object.camera_add(location=(-0.22, -4.68, 1.24))
    cam = bpy.context.active_object
    cam.name = "ProductCamera"
    bpy.context.scene.camera = cam
    cam.data.lens = 38.0
    cam.data.dof.use_dof = True
    cam.data.dof.focus_object = foc
    cam.data.dof.aperture_fstop = 7.1

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-0.18, 0.15, 0.68))
    aim = bpy.context.active_object
    aim.name = "AimTarget"
    trk = cam.constraints.new(type="TRACK_TO")
    trk.target = aim
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"


def main() -> None:
    args = parse_args()
    build_scene(args.freq_ghz)
    configure_optix_gpu_only(args.samples)
    out_p = Path(args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.render.filepath = str(out_p)
    bpy.ops.render.render(write_still=True)
    print(f"[TOKEN-RAN-3D-RENDER-OK] Saved 1920x1080 Cycles OptiX render -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
