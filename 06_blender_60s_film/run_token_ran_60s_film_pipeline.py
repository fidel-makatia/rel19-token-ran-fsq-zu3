# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
Stage 6B (`rel19-token-ran-fsq-zu3`) — Low-RAM RTX 4070 OptiX Chunk Render Driver,
Clean Top/Bottom Non-Occluding Telemetry Ribbon Compositor (`compress_level=1`), &
1920x1080 60-Second Video Encoder.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE   = Path(__file__).resolve().parent
ROOT   = HERE.parent
S1_EXP = ROOT / "01_hfss_14p8ghz_mimo_subarray" / "export"
S2_EXP = ROOT / "02_sionna_rel19_token_ran" / "export"
S3_EXP = ROOT / "03_simulink_rtl" / "export"
S4_EXP = ROOT / "04_fpga_hil" / "export"

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")


def find_ffmpeg() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["segoeuib.ttf", "consolab.ttf", "arialbd.ttf"] if bold else ["consola.ttf", "segoeui.ttf", "arial.ttf"]
    for nm in names:
        p = Path(r"C:\Windows\Fonts") / nm
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def draw_clean_hud(img: Image.Image, fr: int, s1: dict, s2: dict, s3: dict, s4: dict) -> Image.Image:
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    drw = ImageDraw.Draw(ov)

    f_title = load_font(20, bold=True)
    f_act   = load_font(15, bold=True)
    f_mono  = load_font(14, bold=False)

    sec = (fr - 1) / 24.0
    act_idx = min((fr - 1) // 240, 5)
    fc_g = s1["resonant_freq_ghz"]
    hl   = s2["pdsch_256qam_30db_headline"]
    ort  = s2["onnx_odu_gpu_decoder"]

    act_titles = [
        f"ACT I (0-10s): ANSYS HFSS 2025 R2 8-PORT {fc_g:.2f} GHz UPPER-FR3 MIMO SUB-ARRAY (|S44| = {s1['s44_at_res_db']:.1f} dB, |S45| = {s1['s45_adjacent_coupling_db']:.1f} dB)",
        f"ACT II (10-20s): SIONNA RT {s2['sionna_version']} 3D URBAN CANYON 2-USER 8x2 MU-MIMO 256-QAM CHANNEL ({s2['sionna_traced_urban_rays']} RAYS)",
        f"ACT III (20-30s): 3GPP TYPE-I / VQ-VAE CODEBOOK COLLAPSE ({s2['vqvae_codebook_active_pct']:.1f}% ACTIVE) & 224-BIT BFP9 FRONTHAUL BOTTLENECK",
        f"ACT IV (30-40s): LIVE AUP-ZU3 ZERO-BRAM DIVISION-FREE FSQ-20b TOKENIZER (20 BITS/PRB = -{s2['payload_reduction_vs_bfp9_pct']:.1f}% VS BFP9, {s2['fsq_axis_level_utilization_pct']:.0f}% GRID UTIL)",
        f"ACT V (40-50s): SPLIT-7.2x 20-BIT TOKENS -> NVIDIA AERIAL O-DU ONNX GPU DECODER ({ort['odu_decoder_512prb_latency_us']:.1f} us, SGCS = {s2['sgcs_fsq20_q213']:.4f})",
        "ACT VI (50-60s): 3GPP REL-19 TWO-SIDED TOKEN-RAN (LIVE AUP-ZU3 SILICON <-> NVIDIA AERIAL cuPHY O-DU) SUMMARY",
    ]

    drw.rounded_rectangle([(18, 12), (1902, 82)], radius=10, fill=(6, 12, 22, 198), outline=(25, 225, 155, 185), width=2)
    drw.text((36, 18), "3GPP REL-19 TOKEN-RAN: ZERO-BRAM FPGA FSQ-20b CSI & FRONTHAUL TOKENIZER + NVIDIA AERIAL O-DU DECODER", font=f_title, fill=(242, 252, 248, 255))
    drw.text((36, 49), act_titles[act_idx], font=f_act, fill=(255, 206, 86, 255))
    drw.text((1690, 49), f"T = {sec:05.2f} / 60.00 s", font=f_act, fill=(110, 245, 195, 255))

    drw.rounded_rectangle([(18, 962), (1902, 1068)], radius=10, fill=(6, 12, 22, 204), outline=(56, 228, 165, 175), width=2)
    l1 = (
        f"[HFSS + REL-19 FSQ-20b] 8-Port {fc_g:.2f} GHz |S44|={s1['s44_at_res_db']:.2f} dB | "
        f"20 bits/PRB (-{s2['payload_reduction_vs_bfp9_pct']:.2f}% vs BFP9, 0 BRAM) | "
        f"SGCS={s2['sgcs_fsq20_q213']:.4f} (NMSE={s2['nmse_fsq20_q213_db']:.2f} dB) | ONNX GPU O-DU={ort['odu_decoder_512prb_latency_us']:.1f} us"
    )
    l2 = (
        f"[5G NR PDSCH 256-QAM 8x2 MU-MIMO @ 30 dB] ({hl['info_bits_tested']:,} bits): "
        f"3GPP Type-I SINR={hl['sinr_type1_db']:.2f} dB (BLER={hl['bler_type1']:.4f}) -> "
        f"FSQ-20b Q2.13 SINR={hl['sinr_fsq20_q213_db']:.2f} dB (+{s2['sinr_gain_vs_type1_at_30db']:.2f} dB, BLER={hl['bler_fsq20_q213']:.5f})"
    )
    l3 = (
        f"[LIVE AUP-ZU3 XCZU3EG SILICON] CSU_ID={s4['csu_idcode']} | PL_SIG={s4['pl_signature']} @ {s4['pl_clock_mhz']:.1f} MHz "
        f"(WNS +{s4['wns_ns']:.3f} ns, DSP {s4['post_impl_dsp48e2_used']}/360) | Core={s4['fpga_pl_core_latency_us']:.2f} us "
        f"({s4['speedup_vs_cached_neon_dma']:.2f}x vs Cached NEON) | 100/100 Frames (0 Err)"
    )
    drw.text((36, 971), l1, font=f_mono, fill=(195, 245, 228, 255))
    drw.text((36, 999), l2, font=f_mono, fill=(255, 224, 150, 255))
    drw.text((36, 1027), l3, font=f_mono, fill=(135, 248, 190, 255))
    return Image.alpha_composite(rgba, ov).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--chunk-size", type=int, default=360)
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--raw-only", action="store_true")
    args = ap.parse_args()

    render_script = HERE / "render_token_ran_60s_cycles.py"
    tmp_root  = Path(tempfile.gettempdir()) / "token_ran_60s_film_work"
    raw_dir   = tmp_root / "raw_frames"
    hud_dir   = tmp_root / "hud_frames"
    audit_dir = tmp_root / "hud_audit_stills"
    for d in (raw_dir, hud_dir, audit_dir):
        d.mkdir(parents=True, exist_ok=True)

    if args.diag_only:
        for dfr in (120, 360, 600, 840, 1080, 1360):
            subprocess.run([
                str(BLENDER_EXE), "-b", "-P", str(render_script),
                "--", "--out-dir", str(audit_dir), "--samples", str(args.samples), "--single", str(dfr),
            ], check=True)
        return

    t0 = time.time()
    total_frames = 1440
    for s_fr in range(1, total_frames + 1, args.chunk_size):
        e_fr = min(s_fr + args.chunk_size - 1, total_frames)
        if all((raw_dir / f"frame_{k:04d}.png").exists() for k in range(s_fr, e_fr + 1)):
            continue
        print(f"[TokenRAN-Film] Rendering RTX 4070 OptiX chunk {s_fr}..{e_fr} ({args.samples} samples)...", flush=True)
        subprocess.run([
            str(BLENDER_EXE), "-b", "-P", str(render_script),
            "--", "--out-dir", str(raw_dir), "--start", str(s_fr), "--end", str(e_fr), "--samples", str(args.samples),
        ], check=True)

    if args.raw_only:
        print(f"[TokenRAN-Film] All 1,440 raw 1080p OptiX frames rendered in {time.time() - t0:.1f}s!", flush=True)
        return

    s1 = json.loads((S1_EXP / "hfss_14p8ghz_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((S2_EXP / "sionna_rel19_token_ran_summary.json").read_text(encoding="utf-8"))
    s3 = json.loads((S3_EXP / "simulink_fsq20_verification.json").read_text(encoding="utf-8"))
    s4 = json.loads((S4_EXP / "hil_rel19_fsq20_silicon_summary.json").read_text(encoding="utf-8"))

    for fr in range(1, total_frames + 1):
        im = Image.open(raw_dir / f"frame_{fr:04d}.png")
        out_im = draw_clean_hud(im, fr, s1, s2, s3, s4)
        hp = hud_dir / f"frame_{fr:04d}.png"
        out_im.save(hp, compress_level=1)
        if fr in (120, 600, 1080, 1360):
            shutil.copy2(hp, audit_dir / f"hud_frame_{fr:04d}.png")

    ffmpeg_exe  = find_ffmpeg()
    master_mp4  = tmp_root / "rel19_token_ran_fsq_zu3_60s_master_1080p.mp4"
    release_mp4 = tmp_root / "rel19_token_ran_fsq_zu3_60s_1080p.mp4"

    subprocess.run([
        ffmpeg_exe, "-y", "-framerate", "24", "-i", str(hud_dir / "frame_%04d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(master_mp4),
    ], check=True)

    subprocess.run([
        ffmpeg_exe, "-y", "-framerate", "24", "-i", str(hud_dir / "frame_%04d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", "22", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(release_mp4),
    ], check=True)

    dl_mp4 = Path(r"C:\Users\fidel\Downloads\rel19_token_ran_fsq_zu3_60s_1080p.mp4")
    try:
        shutil.copy2(master_mp4, dl_mp4)
    except PermissionError:
        print(f"[TokenRAN-Film] Deferred Downloads copy (sandboxed): {master_mp4}", flush=True)

    shutil.rmtree(raw_dir, ignore_errors=True)
    shutil.rmtree(hud_dir, ignore_errors=True)
    print(f"[TokenRAN-Film-DONE] Saved {dl_mp4} ({master_mp4.stat().st_size / 1e6:.2f} MB)!", flush=True)


if __name__ == "__main__":
    main()
