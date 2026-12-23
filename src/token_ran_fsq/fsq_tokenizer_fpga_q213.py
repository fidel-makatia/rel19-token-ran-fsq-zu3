# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
Bit-Exact Fixed-Point (`Q2.13`, `sfix16_En13`) Hardware Reference for the 3GPP Rel-19
Two-Sided Neural CSI & Split-7.2x Fronthaul Finite-Scalar-Quantized (`FSQ-20b`) Tokenizer
(`FSQ_TOKENIZER_DUT`, `II = 1`, `0` Dividers, `0` Codebook BRAMs, `128` `16x16` Multipliers).

Architecture (per 8-Antenna Complex PRB Feature Vector `x_16` in `Q2.13`):
  - Stage 1-2: Runtime-Reconfigurable `8 x 16` `Q2.13` Linear Bottleneck Projection + Bias
               (`128` `16x16` multipliers + 16-way balanced adder tree -> `z_8` in `Q2.13`)
  - Stage 3  : Hardware-Friendly Piecewise-Linear Bounded Activation (`HardTanh` + `1/8` slope clamp
               into `[-1.0, +1.0]` = `[-8192, +8192]` in `Q2.13`)
  - Stage 4  : Division-Free Finite Scalar Quantization (`FSQ`) onto Heterogeneous Integer Grid
               `L = [8, 8, 8, 8, 4, 4, 4, 4]` (`3+3+3+3 + 2+2+2+2 = 20 bits / PRB` = `-91.07%` vs `BFP9`!):
               - Lanes `0..3` (`L=8`, `3` bits, levels `0..7`): `idx = clip(((u + 8192) * 7 + 8192) >> 14, 0, 7)`
               - Lanes `4..7` (`L=4`, `2` bits, levels `0..3`): `idx = clip(((u + 8192) * 3 + 8192) >> 14, 0, 3)`
               Packs all 8 indices into a single **20-bit discrete `FSQ` token word `tok20`** (`0 .. 1,048,575`)
               AND outputs the exact dequantized `Q2.13` code coordinates `q_hat[0..7]`!
"""

from __future__ import annotations

from dataclasses import dataclass
import zlib
import numpy as np

Q13_SHIFT = 13
Q13_ONE   = 1 << Q13_SHIFT  # 8192 = +1.0 in Q2.13
N_PRB_FRAME = 512           # 512 PRB-symbol tokens per DMA burst -> 512 x 8 = 4,096 output int16 words!

# Exact Q2.13 dequantized reconstruction levels for L=8 (0..7 -> -1..+1) and L=4 (0..3 -> -1..+1)
FSQ_DEQ_L8_S16 = np.array([-8192, -5851, -3511, -1170, 1170, 3511, 5851, 8192], dtype=np.int16)
FSQ_DEQ_L4_S16 = np.array([-8192, -2731,  2731,  8192], dtype=np.int16)


def quantize_q213(val: np.ndarray | float) -> np.ndarray | int:
    arr = np.asarray(val, dtype=np.float64)
    q = np.clip(np.round(arr * Q13_ONE), -32768, 32767).astype(np.int16)
    return int(q) if np.ndim(val) == 0 else q


def _sat16(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -32768, 32767).astype(np.int64)


def crc32_int16_le(words_s16: np.ndarray) -> int:
    raw = np.ascontiguousarray(words_s16, dtype="<i2").tobytes()
    return int(zlib.crc32(raw) & 0xFFFFFFFF)


@dataclass
class FSQTokenizerHeaderQ213:
    """144-word (`18 x 128-bit` AXI4-Stream beats) 3GPP Rel-19 FSQ-20b Encoder Weight & Bias Header:
      - `beats 0`     (`0..7`):   `[in_gain_q13, active_flag, token_mode, frame_id, 0, 0, 0, 0]`
      - `beats 1`     (`8..15`):  `bias_8[0..7]` in `Q2.13`
      - `beats 2..17` (`16..143`): `W_proj[8, 16]` (`128` `int16` weights = `256 bytes` total encoder!)
    """
    in_gain: float = 1.0
    frame_id: int = 1
    bias_8: np.ndarray | None = None      # float64 [8]
    w_proj_8x16: np.ndarray | None = None # float64 [8, 16]

    def to_int16_144(self) -> np.ndarray:
        hdr = np.zeros(144, dtype=np.int16)
        hdr[0] = quantize_q213(self.in_gain)
        hdr[1] = np.int16(1)
        hdr[2] = np.int16(20)  # 20 bits/PRB FSQ mode
        hdr[3] = np.int16(self.frame_id & 0x7FFF)

        b8 = np.zeros(8, dtype=np.float64) if self.bias_8 is None else np.asarray(self.bias_8, dtype=np.float64)[:8]
        hdr[8:16] = quantize_q213(b8)

        w = np.eye(8, 16, dtype=np.float64) if self.w_proj_8x16 is None else np.asarray(self.w_proj_8x16, dtype=np.float64).reshape(8, 16)
        hdr[16:144] = quantize_q213(w).reshape(128)
        return hdr


def sim_fsq_tokenizer_q213_bit_exact(
    x16_s16: np.ndarray,
    hdr144_s16: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Bit-exact 5-stage `II = 1` `Q2.13` simulation of `FSQ_TOKENIZER_DUT`.

    Args:
        x16_s16: `[N, 16]` `int16` 8-antenna complex I/Q PRB feature vector
        hdr144_s16: `[144]` `int16` configuration + `8`-dim bias + `8x16` `Q2.13` projection matrix
    Returns:
        - `out_beat8_s16`: `[N, 8]` `int16`:
            - `out[:, 0..5]`: dequantized `Q2.13` FSQ coordinates `q_hat[0..5]`
            - `out[:, 6]`:    packed low-12-bit FSQ token `(idx3<<9)|(idx2<<6)|(idx1<<3)|idx0` (`0..4095`)
            - `out[:, 7]`:    packed high-8-bit FSQ token `(idx7<<6)|(idx6<<4)|(idx5<<2)|idx4` (`0..255`)
              (Together `out[:, 6]` + `(out[:, 7] << 12)` form the exact **20-bit discrete Rel-19 FSQ token**!)
        - `tokens_u32`: `[N]` `uint32` 20-bit discrete FSQ tokens (`0 .. 1,048,575`)
        - `unique_tokens`: number of distinct active FSQ tokens observed in this frame
    """
    x = np.asarray(x16_s16, dtype=np.int64)
    assert x.ndim == 2 and x.shape[1] == 16
    n = x.shape[0]

    h = np.asarray(hdr144_s16, dtype=np.int64)
    in_gain = int(h[0])
    b8      = h[8:16]                  # [8]
    W       = h[16:144].reshape(8, 16) # [8, 16]

    # Stage 1: Input Dynamic-Range Pre-Scaling (`16` 16x16 multipliers)
    xs = _sat16((x * in_gain) >> Q13_SHIFT)  # [N, 16]

    # Stage 2 & 3: 8x16 Learned Linear Bottleneck Projection (`128` 16x16 multipliers + 16-way adder tree)
    acc = np.zeros((n, 8), dtype=np.int64)
    for r in range(8):
        for c in range(16):
            acc[:, r] += xs[:, c] * int(W[r, c])
    z = _sat16((acc >> Q13_SHIFT) + b8[None, :])  # [N, 8]

    # Stage 4: Shift-Friendly Bounded Activation (`u = clip(z, -8192, +8192)`)
    u = np.clip(z, -8192, 8192)  # [-1.0, +1.0] in Q2.13

    # Stage 5: Division-Free Finite Scalar Quantization (`L = [8,8,8,8, 4,4,4,4]` -> 20 bits!)
    idx = np.zeros((n, 8), dtype=np.int64)
    q_hat = np.zeros((n, 8), dtype=np.int16)
    for d in range(4):
        idx_d = np.clip(((u[:, d] + 8192) * 7 + 8192) >> 14, 0, 7)
        idx[:, d] = idx_d
        q_hat[:, d] = FSQ_DEQ_L8_S16[idx_d]
    for d in range(4, 8):
        idx_d = np.clip(((u[:, d] + 8192) * 3 + 8192) >> 14, 0, 3)
        idx[:, d] = idx_d
        q_hat[:, d] = FSQ_DEQ_L4_S16[idx_d]

    tok_lo12 = ((idx[:, 3] << 9) | (idx[:, 2] << 6) | (idx[:, 1] << 3) | idx[:, 0]).astype(np.int16)
    tok_hi8  = ((idx[:, 7] << 6) | (idx[:, 6] << 4) | (idx[:, 5] << 2) | idx[:, 4]).astype(np.int16)
    tokens_u32 = ((tok_hi8.astype(np.uint32) << 12) | tok_lo12.astype(np.uint32))

    out_beat8 = np.zeros((n, 8), dtype=np.int16)
    out_beat8[:, :6] = q_hat[:, :6]
    out_beat8[:, 6]  = tok_lo12
    out_beat8[:, 7]  = tok_hi8
    return out_beat8, tokens_u32, int(len(np.unique(tokens_u32)))


def unpack_dequantized_fsq8_q213(out_beat8_s16: np.ndarray) -> np.ndarray:
    """Recover all 8 normalized float64 FSQ coordinates `[-1.0, +1.0]` solely from the 20-bit token
    stored in `out_beat8_s16[:, 6:8]` (proving true 20-bit wireline transport!).
    """
    b = np.asarray(out_beat8_s16, dtype=np.int64)
    lo12 = b[:, 6] & 0xFFF
    hi8  = b[:, 7] & 0xFF
    q8 = np.zeros((len(b), 8), dtype=np.float64)
    for d in range(4):
        idx_d = (lo12 >> (3 * d)) & 0x7
        q8[:, d] = FSQ_DEQ_L8_S16[idx_d].astype(np.float64) / 8192.0
    for d in range(4):
        idx_d = (hi8 >> (2 * d)) & 0x3
        q8[:, 4 + d] = FSQ_DEQ_L4_S16[idx_d].astype(np.float64) / 8192.0
    return q8


def pack_fsq_tokenizer_dma_frame(
    h_prb_8ant_complex: np.ndarray,
    hdr: FSQTokenizerHeaderQ213,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Pack `512` PRBs x `8` complex antennas (`[512, 8]`) + 144-word (`18`-beat) Header into:
      - `tx_beats`: `[1042, 8]` `int16` (`18` header beats + `1024` 128-bit PRB antenna beats)
      - `rx_beats`: `[512, 8]` `int16` (`4,096` `int16` words carrying `q_hat[0..5]` + `20-bit FSQ token`)
      - `crc_u32`: IEEE 802.3 CRC-32 across all `4,096` `int16` output words
      - `unique_toks`: active distinct 20-bit FSQ tokens in this frame
    """
    hc = np.asarray(h_prb_8ant_complex, dtype=np.complex128)
    assert hc.shape == (N_PRB_FRAME, 8)
    hdr144 = hdr.to_int16_144()

    xr = quantize_q213(hc.real)
    xi = quantize_q213(hc.imag)
    x16 = np.stack([xr, xi], axis=-1).reshape(N_PRB_FRAME, 16)

    tx_beats = np.zeros((18 + 2 * N_PRB_FRAME, 8), dtype=np.int16)
    tx_beats[:18, :] = hdr144.reshape(18, 8)
    tx_beats[18::2, :] = x16[:, :8]
    tx_beats[19::2, :] = x16[:, 8:]

    rx_beats, _, uniq_cnt = sim_fsq_tokenizer_q213_bit_exact(x16, hdr144)
    crc_u32 = crc32_int16_le(rx_beats.reshape(-1))
    return tx_beats, rx_beats, crc_u32, uniq_cnt
