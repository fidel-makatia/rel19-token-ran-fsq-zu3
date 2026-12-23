# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""
`token_ran_fsq`: 3GPP Rel-19 Two-Sided Neural CSI & Split-7.2x Fronthaul Finite-Scalar-Quantized
(`FSQ-20b`) Tokenizer on Live Zynq UltraScale+ (`Real Digital AUP-ZU3`) & ONNX/CUDA O-DU Decoder.
"""

from .fsq_tokenizer_fpga_q213 import (
    FSQ_DEQ_L4_S16,
    FSQ_DEQ_L8_S16,
    FSQTokenizerHeaderQ213,
    crc32_int16_le,
    pack_fsq_tokenizer_dma_frame,
    quantize_q213,
    sim_fsq_tokenizer_q213_bit_exact,
    unpack_dequantized_fsq8_q213,
)
from .rel19_fsq_neural_codec import (
    HardwareAwareFSQCodec,
    Rel19NeuralCSIDecoderNet,
    VQVAECSICodecBaseline,
    export_cuphy_token_ran_hdf5_tv,
    verify_cuphy_token_ran_hdf5_tv,
)

__all__ = [
    "FSQ_DEQ_L4_S16",
    "FSQ_DEQ_L8_S16",
    "FSQTokenizerHeaderQ213",
    "HardwareAwareFSQCodec",
    "Rel19NeuralCSIDecoderNet",
    "VQVAECSICodecBaseline",
    "crc32_int16_le",
    "export_cuphy_token_ran_hdf5_tv",
    "pack_fsq_tokenizer_dma_frame",
    "quantize_q213",
    "sim_fsq_tokenizer_q213_bit_exact",
    "unpack_dequantized_fsq8_q213",
    "verify_cuphy_token_ran_hdf5_tv",
]
