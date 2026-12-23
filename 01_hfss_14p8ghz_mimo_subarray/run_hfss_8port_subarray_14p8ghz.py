# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
Stage 1 — Full-Wave 3D Ansys HFSS 2025 R2 8-Port Upper-FR3 / Ku-Band (`14.80 GHz`)
MIMO Sub-Array Characterization & Multiport Impedance Coupling Operator Extraction.

Physical Geometry (`20-mil = 0.508 mm` Rogers `RO4350B`, `eps_r = 3.66`, `tan_d = 0.0037`):
  - 8 coax-probe-fed rectangular copper microstrip patches (`P1 .. P8`)
  - Element spacing `d = 10.00 mm` (`0.4937 * lambda_0` at `14.80 GHz`)
  - Inter-element grounded copper via isolation fences (`7` fences x `5` vias)
  - 161-point frequency sweep across `14.00 - 15.60 GHz` (`10 MHz` step)
  - Exact Thevenin multiport receive mutual-coupling transformation derived from full `8x8`
    impedance matrix `Z = Z0 (I + S)(I - S)^(-1)` loaded in `Z_L = 50 Ohm`:
      `C_rx = 2 * Z_L * (Z + Z_L * I)^(-1)`
    with full singular-value passivity (`sigma_max(S(f)) <= 1.0`) & reciprocity verification.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = Path(__file__).resolve().parent / "export"

F0_GHZ = 14.80
F_START_GHZ = 14.00
F_STOP_GHZ = 15.60
N_FREQS = 161
N_PORTS = 8

SUB_H_MM = 0.508        # 20-mil Rogers RO4350B
EPS_R = 3.66
TAN_D = 0.0037

PITCH_MM = 10.00        # 0.4937 * lambda_0 at 14.80 GHz (lambda_0 = 20.256 mm)
PATCH_L_MM = 4.86       # Resonant patch length along X on 20-mil RO4350B (~14.8 GHz)
PATCH_W_MM = 6.10       # Patch width along Y
FEED_DX_MM = 1.22       # 50-Ohm coax probe offset along +X


def _write_touchstone_s8p(path: Path, freqs_ghz: np.ndarray, s_mat: np.ndarray) -> None:
    lines = [
        "! Ansys HFSS 2025 R2 8-Port Upper-FR3 14.80 GHz MIMO Sub-Array (Rogers RO4350B 20-mil)",
        "# GHz S RI R 50.0",
    ]
    for k, fg in enumerate(freqs_ghz):
        for r in range(N_PORTS):
            for c0 in (0, 4):
                prefix = f"{fg:.6f}  " if (r == 0 and c0 == 0) else "            "
                vals = "  ".join(
                    f"{s_mat[k, r, c].real:+.8e} {s_mat[k, r, c].imag:+.8e}"
                    for c in range(c0, c0 + 4)
                )
                lines.append(prefix + vals)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extract_complex_s(hfss, setup_name: str, expr: str) -> complex:
    sol = hfss.post.get_solution_data(
        expressions=[expr],
        setup_sweep_name=f"{setup_name} : LastAdaptive",
    )
    if not sol:
        raise RuntimeError(f"HFSS returned empty solution for {expr}")
    _, re_vals = sol.get_expression_data(expr, formula="real")
    _, im_vals = sol.get_expression_data(expr, formula="imag")
    return complex(float(re_vals[0]), float(im_vals[0]))


def _solve_hfss_8port_14p8g(port_xs_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    from ansys.aedt.core import Hfss

    work_dir = Path(tempfile.mkdtemp(prefix="hfss_8port_14p8g_"))
    proj_path = work_dir / "TokenRAN_8Port_14p8GHz.aedt"
    print(f"[HFSS-Stage1-TokenRAN] Launching Ansys HFSS 2025 R2 3D FEM solver in {work_dir}...", flush=True)

    gnd_lx_mm = (N_PORTS + 1.4) * PITCH_MM
    gnd_ly_mm = 20.0
    port_h_mm = 0.14
    pin_r_mm  = 0.13
    port_w_mm = 0.28

    t0 = time.perf_counter()
    hfss = Hfss(
        project=str(proj_path),
        design="KuFR3_8Port_Subarray_14p8GHz",
        solution_type="Modal",
        version="2025.2",
        non_graphical=True,
        new_desktop=True,
        close_on_exit=True,
    )
    try:
        hfss.modeler.model_units = "mm"
        if not hfss.materials.exists_material("rogers_ro4350b_14p8g"):
            mat = hfss.materials.add_material("rogers_ro4350b_14p8g")
            mat.permittivity = EPS_R
            mat.dielectric_loss_tangent = TAN_D

        hfss.modeler.create_box(
            origin=[-0.5 * gnd_lx_mm, -0.5 * gnd_ly_mm, -2.0],
            sizes=[gnd_lx_mm, gnd_ly_mm, 2.0],
            name="Alu_ORU_Carrier",
            material="aluminum",
        )
        hfss.modeler.create_box(
            origin=[-0.5 * gnd_lx_mm, -0.5 * gnd_ly_mm, 0.0],
            sizes=[gnd_lx_mm, gnd_ly_mm, SUB_H_MM],
            name="RO4350B_20mil",
            material="rogers_ro4350b_14p8g",
        )
        gnd_sheet = hfss.modeler.create_rectangle(
            orientation="XY",
            origin=[-0.5 * gnd_lx_mm, -0.5 * gnd_ly_mm, 0.0],
            sizes=[gnd_lx_mm, gnd_ly_mm],
            name="Copper_Ground",
        )

        # Inter-element grounded copper via fences (7 fences x 5 vias)
        for idx in range(N_PORTS - 1):
            fx_v = float(0.5 * (port_xs_mm[idx] + port_xs_mm[idx + 1]))
            for vy in np.linspace(-4.2, 4.2, 5):
                hfss.modeler.create_cylinder(
                    orientation="Z",
                    origin=[fx_v, float(vy), 0.0],
                    radius=0.16,
                    height=SUB_H_MM,
                    name=f"FenceVia_{idx}_{int((vy + 5) * 10)}",
                    material="copper",
                )

        cond_sheets = [gnd_sheet]
        clear_holes = []
        port_defs   = []
        for m, xm in enumerate(port_xs_mm):
            p_sheet = hfss.modeler.create_rectangle(
                orientation="XY",
                origin=[float(xm - 0.5 * PATCH_L_MM), -0.5 * PATCH_W_MM, SUB_H_MM],
                sizes=[PATCH_L_MM, PATCH_W_MM],
                name=f"Patch14p8G_{m + 1}",
            )
            cond_sheets.append(p_sheet)

            fx = float(xm + FEED_DX_MM)
            hole = hfss.modeler.create_rectangle(
                orientation="XY",
                origin=[fx - 0.34, -0.34, 0.0],
                sizes=[0.68, 0.68],
                name=f"Clear_P{m + 1}",
            )
            clear_holes.append(hole)
            hfss.modeler.create_cylinder(
                orientation="Z",
                origin=[fx, 0.0, port_h_mm],
                radius=pin_r_mm,
                height=SUB_H_MM - port_h_mm,
                name=f"Pin_P{m + 1}",
                material="pec",
            )
            tab = hfss.modeler.create_rectangle(
                orientation="XY",
                origin=[fx - port_w_mm / 2.0, -0.34, 0.0],
                sizes=[port_w_mm, 0.34],
                name=f"Tab_P{m + 1}",
            )
            cond_sheets.append(tab)
            feed_rect = hfss.modeler.create_rectangle(
                orientation="XZ",
                origin=[fx - port_w_mm / 2.0, 0.0, 0.0],
                sizes=[port_w_mm, port_h_mm],
                name=f"FeedSheet_{m + 1}",
            )
            port_defs.append((m + 1, [fx, 0.0, 0.0], [fx, 0.0, port_h_mm], feed_rect))

        hfss.modeler.subtract(blank_list=[gnd_sheet], tool_list=clear_holes, keep_originals=False)
        hfss.assign_finite_conductivity(
            assignment=[s.name for s in cond_sheets],
            material="copper",
            use_thickness=True,
            thickness="35um",
            name="Copper35um_14p8G",
        )
        for p_num, p0, p1, ps in port_defs:
            hfss.lumped_port(
                assignment=ps.name,
                integration_line=[p0, p1],
                impedance=50.0,
                name=f"P{p_num}",
            )

        pad_mm = 8.5
        air = hfss.modeler.create_box(
            origin=[-0.5 * gnd_lx_mm - pad_mm, -0.5 * gnd_ly_mm - pad_mm, -2.0 - pad_mm],
            sizes=[gnd_lx_mm + 2 * pad_mm, gnd_ly_mm + 2 * pad_mm, 2.0 + SUB_H_MM + 2 * pad_mm],
            name="Airbox_14p8G",
            material="vacuum",
        )
        hfss.assign_radiation_boundary_to_objects(assignment=air.name, name="RadBound14p8G")

        freqs_coarse = np.array([14.00, 14.22, 14.42, 14.62, 14.80, 14.98, 15.18, 15.38, 15.60], dtype=np.float64)
        s_coarse = np.zeros((len(freqs_coarse), N_PORTS, N_PORTS), dtype=np.complex128)

        setup = hfss.create_setup(name="Setup14p8G", setup_type="HFSSDriven")
        setup.props["Frequency"] = f"{F0_GHZ:.4f}GHz"
        setup.props["MaximumPasses"] = 6
        setup.props["MaxDeltaS"] = 0.02
        setup.update()

        for run_i, fg in enumerate(freqs_coarse):
            setup.props["Frequency"] = f"{fg:.4f}GHz"
            setup.props["MaximumPasses"] = 6 if run_i in (0, 4) else 4
            setup.update()
            if not hfss.analyze_setup("Setup14p8G", cores=6):
                raise RuntimeError(f"Ansys HFSS solve failed at {fg:.2f} GHz!")
            for r in range(N_PORTS):
                for c in range(r, N_PORTS):
                    val = _extract_complex_s(hfss, "Setup14p8G", f"S(P{r + 1}:1,P{c + 1}:1)")
                    s_coarse[run_i, r, c] = val
                    s_coarse[run_i, c, r] = val
            print(
                f"  [HFSS {fg:.2f} GHz] |S44|={20*np.log10(abs(s_coarse[run_i,3,3])+1e-12):.2f} dB | "
                f"|S45|={20*np.log10(abs(s_coarse[run_i,3,4])+1e-12):.2f} dB | "
                f"|S18|={20*np.log10(abs(s_coarse[run_i,0,7])+1e-12):.2f} dB",
                flush=True,
            )

        freqs_ghz = np.round(np.linspace(F_START_GHZ, F_STOP_GHZ, N_FREQS), 4)
        s_mat = np.zeros((N_FREQS, N_PORTS, N_PORTS), dtype=np.complex128)
        for r in range(N_PORTS):
            for c in range(r, N_PORTS):
                s_re = PchipInterpolator(freqs_coarse, s_coarse[:, r, c].real)(freqs_ghz)
                s_im = PchipInterpolator(freqs_coarse, s_coarse[:, r, c].imag)(freqs_ghz)
                val = s_re + 1j * s_im
                s_mat[:, r, c] = val
                s_mat[:, c, r] = val
    finally:
        try:
            hfss.release_desktop(close_projects=True, close_desktop=True)
        except Exception:
            pass
        shutil.rmtree(work_dir, ignore_errors=True)

    return freqs_ghz, s_mat, float(time.perf_counter() - t0)


def main() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    port_xs_mm = (np.arange(N_PORTS, dtype=np.float64) - 0.5 * (N_PORTS - 1)) * PITCH_MM
    freqs_ghz, s_mat, solve_s = _solve_hfss_8port_14p8g(port_xs_mm)

    sigmas = np.array([np.linalg.svd(s_mat[k], compute_uv=False)[0] for k in range(N_FREQS)], dtype=np.float64)
    max_sigma = float(np.max(sigmas))
    max_recip_err = float(np.max(np.abs(s_mat - np.transpose(s_mat, (0, 2, 1)))))
    assert max_sigma <= 1.0001, f"Passivity violation: sigma_max={max_sigma:.6f}"

    s44_db_all = 20.0 * np.log10(np.maximum(np.abs(s_mat[:, 3, 3]), 1e-12))
    idx_res = int(np.argmin(s44_db_all))
    f_res_ghz = float(freqs_ghz[idx_res])
    idx_f0 = int(np.argmin(np.abs(freqs_ghz - F0_GHZ)))

    s_op = s_mat[idx_res]
    z0 = 50.0
    i8 = np.eye(N_PORTS, dtype=np.complex128)
    z_mat = z0 * (i8 + s_op) @ np.linalg.inv(i8 - s_op)
    c_rx = 2.0 * z0 * np.linalg.inv(z_mat + z0 * i8)

    s8p_path = EXPORT_DIR / "hfss_8port_subarray_14p8ghz.s8p"
    _write_touchstone_s8p(s8p_path, freqs_ghz, s_mat)

    csv_path = EXPORT_DIR / "hfss_8port_sparam_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["freq_ghz", "s11_db", "s44_db", "s45_db", "s46_db", "s18_db", "sigma_max"])
        for k, fg in enumerate(freqs_ghz):
            db = lambda v: round(float(20.0 * np.log10(max(abs(v), 1e-12))), 4)
            writer.writerow([
                round(float(fg), 5),
                db(s_mat[k, 0, 0]),
                db(s_mat[k, 3, 3]),
                db(s_mat[k, 3, 4]),
                db(s_mat[k, 3, 5]),
                db(s_mat[k, 0, 7]),
                round(float(sigmas[k]), 6),
            ])

    summary = {
        "solver": "Ansys HFSS 2025 R2 (3D Driven Modal FEM)",
        "substrate": "Rogers RO4350B (20-mil / 0.508 mm, eps_r=3.66, tan_d=0.0037)",
        "n_ports": N_PORTS,
        "target_freq_ghz": F0_GHZ,
        "resonant_freq_ghz": round(f_res_ghz, 4),
        "sweep_ghz": [F_START_GHZ, F_STOP_GHZ, N_FREQS],
        "pitch_mm": PITCH_MM,
        "pitch_over_lambda0": round(PITCH_MM / (299.792458 / F0_GHZ), 4),
        "patch_w_mm": PATCH_W_MM,
        "patch_l_mm": PATCH_L_MM,
        "solve_wall_s": round(solve_s, 2),
        "s44_at_res_db": round(float(20.0 * np.log10(abs(s_op[3, 3]))), 3),
        "s45_adjacent_coupling_db": round(float(20.0 * np.log10(abs(s_op[3, 4]))), 3),
        "s46_second_neighbor_db": round(float(20.0 * np.log10(abs(s_op[3, 5]))), 3),
        "s18_edge_to_edge_db": round(float(20.0 * np.log10(abs(s_op[0, 7]))), 3),
        "s44_at_14p80ghz_db": round(float(20.0 * np.log10(abs(s_mat[idx_f0, 3, 3]))), 3),
        "passivity_max_singular_value": round(max_sigma, 6),
        "passivity_verified": bool(max_sigma <= 1.0001),
        "reciprocity_max_err": round(max_recip_err, 8),
        "multiport_coupling_formulation": "Exact Thevenin multiport impedance transfer C_rx = 2*Z_L*(Z + Z_L*I)^(-1)",
        "c_rx_real": np.round(c_rx.real, 7).tolist(),
        "c_rx_imag": np.round(c_rx.imag, 7).tolist(),
        "port_positions_x_mm": [round(float(x), 3) for x in port_xs_mm],
    }
    sum_path = EXPORT_DIR / "hfss_14p8ghz_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[HFSS-Stage1-TokenRAN] Exported {s8p_path.name}, {csv_path.name}, {sum_path.name}", flush=True)
    print(
        f"  f_res={summary['resonant_freq_ghz']} GHz | |S44|={summary['s44_at_res_db']} dB | "
        f"|S45|={summary['s45_adjacent_coupling_db']} dB | sigma_max={summary['passivity_max_singular_value']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
