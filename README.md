# 3GPP Rel-19 Token-RAN (`rel19-token-ran-fsq-zu3`)

**Zero-BRAM Finite-Scalar-Quantized (`FSQ-20b`) Two-Sided Neural CSI & O-RAN Split-7.2x Fronthaul Tokenizer — From Full-Wave 14.85 GHz 8-Port Ansys HFSS Electromagnetics and NVIDIA Sionna RT to Simulink HDL Coder RTL, Live Zynq UltraScale+ (`AUP-ZU3`) Silicon, and Sub-ms ONNX GPU Aerial O-DU Reconstruction**

![3GPP Rel-19 Token-RAN Flagship Cover](docs/figures/showcase_01_flagship_cover_1080p.png)

> **Executive Summary:** 3GPP Release 19 (*TR 38.843*) introduces **two-sided AI/ML CSI compression**, yet conventional Vector-Quantized Autoencoders (`VQ-VAE`) suffer from severe **codebook collapse**, require multi-kilobyte on-chip BRAM lookup tables, and incur $O(K \cdot D)$ Euclidean nearest-neighbor search overhead on UE/O-RU silicon. **`rel19-token-ran-fsq-zu3`** solves this hardware–algorithm bottleneck by co-designing a **`256`-byte (`8 × 16` `Q2.13`) quantization-aware linear encoder** with **division-free, zero-BRAM Finite Scalar Quantization (`FSQ-20b`, integer grid $L = [8,8,8,8,4,4,4,4] = 20\text{ bits/PRB}$)** on a physical **Real Digital `AUP-ZU3` (`AMD Zynq UltraScale+ XCZU3EG`) FPGA**, paired with an **ONNX Runtime CUDA (`CUDAExecutionProvider`) Residual-MLP Decoder** on the **NVIDIA Aerial O-DU**. Across unseen `14.85 GHz` Upper-FR3 3D urban channels incorporating exact HFSS multiport impedance mutual coupling, `FSQ-20b` reduces per-PRB payload by **`-91.07%` vs. O-RAN `BFP9`** (`224 → 20 bits/PRB`) and **`-58.33%` vs. 3GPP `Type-II`**, achieves **`SGCS = 0.9560` (`NMSE = -12.85 dB`)** with **`100%` scalar grid utilization (zero codebook collapse)**, improves `8×2` MU-MIMO `256-QAM` effective SINR by **`+11.10 dB` over 3GPP `Type-I`** (`BLER: 0.9000 → 0.00278`), and executes in **`6.987 µs` core / `9.981 µs` AXI-DMA** on live `AUP-ZU3` silicon (`100 / 100` distinct MIMO frames = `409,600` verified `int16` words with `0` bit errors).

---

## Key Results (Simulated Wireless/EM Metrics vs. Measured Live Hardware Silicon)

| Engineering Domain | Metric | Result | Evidence / Qualification |
| :--- | :--- | :--- | :--- |
| **Stage 1: Ansys HFSS 2025 R2** | 8-Port `14.85 GHz` Return Loss (`|S44|`) & Coupling (`|S45|`) | **`-13.74 dB` / `-18.47 dB`** | Full-wave 3D FEM (`161` pts, `20-mil` Rogers `RO4350B`, $\sigma_{\max} = 0.80781 \le 1.0$) |
| **Stage 2: 3GPP Rel-19 Compression** | Payload vs. O-RAN `BFP9` (`224 b`) / 3GPP `Type-II` (`48 b`) | **`20 bits/PRB` (`-91.07%` / `-58.33%`)** | Raw IQ/CSI PRB bits; unpacked strictly from `20`-bit integer tokens |
| **Stage 2: CSI Fidelity & Collapse** | `FSQ-20b` (`Q2.13`) `SGCS` / `NMSE` / Grid Utilization | **`0.9560` / `-12.85 dB` / `100%`** | Simulated on unseen `14.85 GHz` coupled channels (`VQ-VAE` active: `0.4%`) |
| **Stage 2: 8×2 MU-MIMO 256-QAM** | Post-ZF SINR & LDPC BLER @ `30 dB` (`1,198,080` bits) | **`+11.10 dB` (`BLER 0.9000 → 0.00278`)** | Simulated `5G NR PDSCH 256-QAM LDPC` (`MCS-20`, `R=0.65`) in `Sionna 2.2.1` |
| **Stage 2: NVIDIA Aerial O-DU** | ONNX Runtime GPU (`CUDAExecutionProvider`) 512-PRB Decode | **`1848.81 µs`** | Zero-copy `IoBinding` on NVIDIA GeForce RTX 4070 + `cuPHY` `.h5` TV |
| **Stage 3: Simulink HDL Coder** | 5-Stage `II=1` `FSQ_TOKENIZER_DUT` Bit-Exactness | **`0 / 4,096` LSB Mismatches** | `6` generated Verilog modules (`CRC-32 = 0xCB7F83A4`, `0` dividers, `0` BRAMs) |
| **Stage 4: Live AUP-ZU3 Silicon** | Post-Route Clock, Slack (`WNS` / `TNS`), & DSP48E2s | **`149.999 MHz` (`+0.929 ns` / `0.000 ns`, `144/360`)** | Vivado 2026.1 post-route (`0` codebook BRAMs in `FSQ_TOKENIZER_DUT`; `5` AXI-DMA FIFO BRAM tiles, Est. $F_{\max} = 174.3\text{ MHz}$) |
| **Stage 4: Live AUP-ZU3 Latency** | 512-PRB Tokenization Core / AXI-DMA Round-Trip | **`6.987 µs` / `9.981 µs`** | **`22.85×` core (`15.99×` DMA)** vs. L1/L2-cached 128-bit ARMv8 NEON (`159.62 µs`) |
| **Stage 4: 100-Frame Silicon Audit** | Distinct Unseen MIMO Channel Frames (`COM7` + JTAG) | **`100 / 100` (`409,600` `int16` words, `0` errors)** | `CSU_IDCODE = 0x14710093`, `PL_SIG = 0x1480F520`, `0.2467 µs` register reload |

---

## Complete System Architecture

![System Architecture](docs/figures/showcase_02_system_architecture.png)

## 60-Second `1920×1080` Photorealistic 3D Blender Cycles Demonstration Film

The full 60-second (`1,440`-frame, `1920×1080`, `24 fps`) NVIDIA OptiX ray-traced demonstration film (`rel19_token_ran_fsq_zu3_60s_1080p.mp4`) and raw 3D CAD product render are attached to [**GitHub Release `v1.0.0`**](../../releases/tag/v1.0.0).

---

## Live `Real Digital AUP-ZU3` (`XCZU3EG`) Silicon Verification

![Live FPGA Silicon Verification](docs/figures/showcase_05_fpga_silicon_verification.png)

## Zero-BRAM Finite Scalar Quantization (`FSQ-20b`) vs. O-RAN `BFP9` & `VQ-VAE`

![FSQ Compression & Collapse Elimination](docs/figures/showcase_03_fsq_compression_impact.png)

## 2-User `8×2` MU-MIMO `5G NR 256-QAM` Downlink Precoding Performance

![256-QAM MU-MIMO Performance](docs/figures/showcase_04_256qam_mimo_performance.png)

## 3GPP Rel-19 & NVIDIA Aerial `cuPHY` Interoperability Dashboard

![Interoperability Compliance](docs/figures/showcase_06_rel19_aerial_compliance.png)

---

## IEEE Transactions 300-DPI Technical Figures

| | |
| :---: | :---: |
| ![Fig 1](docs/figures/fig1_hfss_8port_14p8ghz_sparam.png) | ![Fig 2](docs/figures/fig2_rel19_sgcs_nmse_pareto.png) |
| ![Fig 3](docs/figures/fig3_pdsch_256qam_mumimo_bler.png) | ![Fig 4](docs/figures/fig4_cuphy_csi_tracking_and_tokens.png) |
| ![Fig 5](docs/figures/fig5_simulink_zu3_bitexact_overlay.png) | ![Fig 6](docs/figures/fig6_aup_zu3_latency_and_utilization.png) |

---

## Repository Structure & End-to-End Reproduction

```text
rel19-token-ran-fsq-zu3/
├── src/token_ran_fsq/
│   ├── fsq_tokenizer_fpga_q213.py          # Bit-exact Q2.13 division-free FSQ-20b reference & 20-bit wire unpacker
│   └── rel19_fsq_neural_codec.py           # Q2.13 STE QAT codec, VQ-VAE baseline, ONNX GPU exporter, & cuPHY HDF5 TV
├── 01_hfss_14p8ghz_mimo_subarray/          # Ansys HFSS 2025 R2 8-port 14.80 GHz array (.s8p, CSV, Z-matrix C_rx JSON)
├── 02_sionna_rel19_token_ran/              # Sionna RT 2.2.1 3D canyon + 256-QAM LDPC + ONNX + cuPHY .h5 + 100 silicon TVs
├── 03_simulink_rtl/                        # Programmatic MATLAB R2025a Simulink model & HDL Coder Verilog RTL
├── 04_fpga_hil/                            # Vivado 2026.1 150 MHz AXI-DMA build + bare-metal cached NEON & 100-frame HIL
├── 05_figures_audit/                       # 3D Blender Cycles CAD cover + 6 showcase graphics + 6 IEEE figures + README
├── 06_blender_60s_film/                    # 1,440-frame 1920x1080 Cycles OptiX 60s film pipeline
└── tests/verify_token_ran_fsq_end_to_end.py # Independent 7/7 physics, ONNX, cuPHY, Q2.13 100-frame, & silicon audit
```

```powershell
pip install --no-build-isolation -e . --no-deps
python 01_hfss_14p8ghz_mimo_subarray/run_hfss_8port_subarray_14p8ghz.py
python 02_sionna_rel19_token_ran/run_sionna_rel19_fsq_token_bench.py
matlab -batch "run('03_simulink_rtl/build_simulink_fsq_tokenizer.m')"
vivado -mode batch -source 04_fpga_hil/build_zu3_fsq_tokenizer_dma.tcl
python 04_fpga_hil/run_hil_token_ran_zu3.py
python tests/verify_token_ran_fsq_end_to_end.py
```

## Scientific Qualifications & Scope

1. **Simulated Wireless Channel vs. Physical Digital Hardware:** All electromagnetic S-parameters (`01_hfss_14p8ghz_mimo_subarray`), `Sionna RT` 3D ray-traced channels, `SGCS`/`NMSE`, and `5G NR 256-QAM LDPC` BLER curves are **simulated RF/PHY results**. The `AUP-ZU3` (`XCZU3EG`) results (`6.987 µs` core latency, `0 / 409,600` bit mismatches across `100` distinct MIMO frames, `15.99×` speedup over L1/L2-cached 128-bit ARMv8 NEON) are **measured physical digital FPGA silicon results** without over-the-air `14.80 GHz` RF front-end hardware attached.
2. **Payload & Memory Accounting:** The `20 bits/PRB` (`-91.07%` vs. `224-bit` `BFP9`) metric compares raw per-PRB 8-antenna CSI/IQ quantization bits; full Ethernet/eCPRI/UDP transport headers depend on PRB bundling per packet. Within the `AUP-ZU3` PL fabric, the `FSQ_TOKENIZER_DUT` core uses **`0` Block RAM tiles** (`256`-byte register-stored linear encoder + division-free scalar grid thresholds), whereas the surrounding `axi_dma` IP block instantiates `5` BRAM tiles for MM2S/S2MM burst buffering.

<!-- NVIDIA_AERIAL_VALIDATION_START -->
## Official NVIDIA Aerial Ecosystem Validation (`gpu3gppchan` · `aerial-lls` · `aerial-sls`)

In addition to site-specific **NVIDIA Sionna RT** ray tracing and live **Real Digital `AUP-ZU3` (`XCZU3EG`)** FPGA silicon verification, this repository is validated end-to-end against NVIDIA's official **Aerial CUDA-Accelerated RAN** Python simulation suite on **`NVIDIA GeForce RTX 4070 Laptop GPU` (`PyTorch 2.16.0+cu135`)**:

![Official NVIDIA Aerial Ecosystem Validation](docs/figures/nvidia_aerial_ecosystem_validation.png)

| NVIDIA Aerial Library | Validation Scope (`14.85 GHz`, `30 km/h`) | Baseline Result | Proposed Hardware-Aware Result | Verified Status |
| :--- | :--- | :--- | :--- | :--- |
| **[`gpu3gppchan` (`v0.1.7`)](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)** | Standardized 3GPP TR 38.901 `CDL-C` (`100 ns`, $f_d = 412.8\text{ Hz}$, $\mu = 3$) @ `22 dB` SNR | `2.8429` (`3GPP Type-I DFT (20b)`) | **`21.3349`** (`FSQ-20b FPGA Q2.13 (20b, 0 BRAM)`) | `Post-ZF MU-MIMO SINR_dB (higher better)` |
| **[`aerial-lls` (`v0.1.0`)](https://docs.nvidia.com/aerial/lls/overview)** | Official `cuPHY` Link-Level `PUSCH` (`7018`) & `PDSCH` (`3001`) + `Q2.13` Fixed-Point Grid Audit on `cuda:0` | `PUSCH` `0 / 32` bit err | **`PDSCH` `0` detect err · `Q2.13` EVM = `0.0027%`** | `100% cuPHY Pass` |
| **[`aerial-sls` (`v0.1.0`)](https://docs.nvidia.com/aerial/sls/index)** | Multi-Cell (`3` Cells, `24` UEs, `2×4` UPA) Scheduling + `dump_lls()` Bridge | `0.368 Gbps/cell` (`28.6 Mbps` med UE) | **`0.509 Gbps/cell` (`+38.1%`, `38.6 Mbps` med UE)** | `SLS→LLS Bridge (36 allocs)` |

```powershell
pip install aerial-lls aerial-sls gpu3gppchan --extra-index-url https://download.pytorch.org/whl/cu135
python aerial_validation/run_nvidia_aerial_benchmark.py
python tests/test_nvidia_aerial_validation.py
```
<!-- NVIDIA_AERIAL_VALIDATION_END -->

## License

Apache-2.0 — Copyright (c) 2026 Fidel Makatia.
