#!/usr/bin/env python3
"""
QPixelAI Synthetic Qwen4-Architecture Model Generator (.qpix v1)

Generates a valid, self-contained .qpix v1 binary file implementing the exact
Qwen4-35B-A3B hybrid architecture (3:1 Gated DeltaNet + Qwen Sparse Attention +
Top-K Routed MoE + Shared Expert + Layer-2 Engram) scaled down to a tiny test
profile so the C11 engine, LRU expert cache, and NPU simulator can be verified
end-to-end in seconds.
"""

import argparse
import math
import os
import random
import struct
import sys

QPIX_MAGIC = b"QPIX0001"
QPIX_FORMAT_VERSION = 1

DTYPE_F32  = 0
DTYPE_F16  = 1
DTYPE_Q8_0 = 2
DTYPE_Q4_0 = 3
DTYPE_Q2_K = 4

PROFILE_TINY_TEST = 4
ENGRAM_RESIDENT   = 2


def align16(buf: bytearray) -> None:
    rem = len(buf) % 16
    if rem:
        buf.extend(b"\x00" * (16 - rem))


def fp32_to_fp16(val: float) -> int:
    try:
        return struct.unpack("<H", struct.pack("<e", val))[0]
    except OverflowError:
        return 0x7BFF if val > 0 else 0xFBFF


def quantize_row_q4_0(row: list[float]) -> bytes:
    out = bytearray()
    n = len(row)
    nb = (n + 31) // 32
    for b in range(nb):
        base = b * 32
        chunk = [row[base + j] if base + j < n else 0.0 for j in range(32)]
        amax = max(abs(v) for v in chunk)
        d = amax / 7.0
        inv_d = (1.0 / d) if d > 0.0 else 0.0
        out.extend(struct.pack("<H", fp32_to_fp16(d)))
        for j in range(16):
            q0 = max(0, min(15, int(round(chunk[j * 2] * inv_d)) + 8))
            q1 = max(0, min(15, int(round(chunk[j * 2 + 1] * inv_d)) + 8))
            out.append((q0 & 0x0F) | ((q1 & 0x0F) << 4))
    return bytes(out)


def quantize_row_q2_k(row: list[float]) -> bytes:
    out = bytearray()
    n = len(row)
    nb = (n + 63) // 64
    for b in range(nb):
        base = b * 64
        chunk = [row[base + j] if base + j < n else 0.0 for j in range(64)]
        vmin = min(chunk)
        vmax = max(chunk)
        d = (vmax - vmin) / 3.0
        inv_d = (1.0 / d) if d > 0.0 else 0.0
        out.extend(struct.pack("<HH", fp32_to_fp16(d), fp32_to_fp16(vmin)))
        for j in range(16):
            packed = 0
            for k in range(4):
                q = max(0, min(3, int(round((chunk[j * 4 + k] - vmin) * inv_d))))
                packed |= (q & 0x03) << (k * 2)
            out.append(packed)
    return bytes(out)


def quantize_row(row: list[float], dtype: int) -> bytes:
    if dtype == DTYPE_F32:
        return struct.pack(f"<{len(row)}f", *row)
    if dtype == DTYPE_Q4_0:
        return quantize_row_q4_0(row)
    if dtype == DTYPE_Q2_K:
        return quantize_row_q2_k(row)
    raise ValueError(f"Unsupported dtype {dtype}")


def make_rand_matrix(rng: random.Random, rows: int, cols: int, dtype: int, scale: float = 0.08) -> bytes:
    out = bytearray()
    for _ in range(rows):
        row = [rng.gauss(0.0, scale) for _ in range(cols)]
        out.extend(quantize_row(row, dtype))
    return bytes(out)


def make_ones_f32(n: int) -> bytes:
    return struct.pack(f"<{n}f", *([1.0] * n))


def build_tokenizer(vocab_size: int) -> bytes:
    buf = bytearray()
    bos_id, eos_id, pad_id = 256, 257, 258
    buf.extend(struct.pack("<IIII", vocab_size, bos_id, eos_id, pad_id))
    words = [
        "Pixel", "Tensor", "Qwen", "Hello", "world", "AI", "NPU", "TPU",
        "the", "and", "on", "device", "fast", "memory", "model", "11", "Pro"
    ]
    for i in range(vocab_size):
        if i < 256:
            piece = bytes([i])
            score = -10.0
        elif i == bos_id:
            piece = b"<|im_start|>"
            score = 0.0
        elif i == eos_id:
            piece = b"<|im_end|>"
            score = 0.0
        elif i == pad_id:
            piece = b"<|endoftext|>"
            score = 0.0
        elif i - 259 < len(words):
            piece = words[i - 259].encode("utf-8")
            score = -1.0
        else:
            piece = f" tok{i}".encode("utf-8")
            score = -15.0
        buf.extend(struct.pack("<fI", score, len(piece)))
        buf.extend(piece)
    return bytes(buf)


def generate_tiny_qpix(out_path: str, seed: int = 1234) -> None:
    rng = random.Random(seed)

    # Matches QPIX_PROFILE_TINY_TEST in qpixel_config.c
    cfg = {
        "profile_id":        PROFILE_TINY_TEST,
        "vocab_size":        512,
        "hidden_dim":        128,
        "num_layers":        4,    # 3 DeltaNet + 1 QSA
        "deltanet_ratio":    3,
        "qsa_q_heads":       4,
        "qsa_kv_heads":      2,
        "head_dim":          32,
        "qsa_local_window":  16,
        "qsa_sparse_topk":   16,
        "deltanet_heads":    4,
        "deltanet_head_dim": 32,
        "num_experts":       16,
        "top_k_experts":     4,
        "moe_inter_dim":     64,
        "shared_inter_dim":  128,
        "max_seq_len":       256,
        "rope_theta":        1000000.0,
        "rms_norm_eps":      1e-6,
        "engram_layer":      2,
        "engram_table_size": 256,
        "engram_dim":        64,
        "engram_mode":       ENGRAM_RESIDENT,
        "dense_dtype":       DTYPE_Q4_0,
        "expert_dtype":      DTYPE_Q2_K,
        "kv_dtype":          DTYPE_Q8_0,
    }

    H = cfg["hidden_dim"]
    V = cfg["vocab_size"]
    dn_dim = cfg["deltanet_heads"] * cfg["deltanet_head_dim"]
    qsa_q_dim = cfg["qsa_q_heads"] * cfg["head_dim"]
    qsa_kv_dim = cfg["qsa_kv_heads"] * cfg["head_dim"]
    d_dt = cfg["dense_dtype"]
    e_dt = cfg["expert_dtype"]

    # 1. Build Tokenizer section
    tok_bytes = build_tokenizer(V)

    # 2. Build Dense Weights section
    dense = bytearray()
    def add_dense(blob: bytes) -> None:
        align16(dense)
        dense.extend(blob)

    add_dense(make_rand_matrix(rng, V, H, d_dt))  # tok_embeddings

    for l in range(cfg["num_layers"]):
        is_qsa = (l % (cfg["deltanet_ratio"] + 1)) == cfg["deltanet_ratio"]
        if is_qsa:
            add_dense(make_ones_f32(H))
            add_dense(make_rand_matrix(rng, qsa_q_dim, H, d_dt))
            add_dense(make_rand_matrix(rng, qsa_kv_dim, H, d_dt))
            add_dense(make_rand_matrix(rng, qsa_kv_dim, H, d_dt))
            add_dense(make_rand_matrix(rng, H, qsa_q_dim, d_dt))
        else:
            add_dense(make_ones_f32(H))
            add_dense(make_rand_matrix(rng, dn_dim, H, d_dt))
            add_dense(make_rand_matrix(rng, dn_dim, H, d_dt))
            add_dense(make_rand_matrix(rng, dn_dim, H, d_dt))
            add_dense(make_rand_matrix(rng, cfg["deltanet_heads"], H, d_dt))
            add_dense(make_rand_matrix(rng, cfg["deltanet_heads"], H, d_dt))
            add_dense(make_rand_matrix(rng, dn_dim, H, d_dt))
            add_dense(make_rand_matrix(rng, H, dn_dim, d_dt))
            add_dense(make_ones_f32(cfg["deltanet_head_dim"]))

        # MoE dense components
        add_dense(make_ones_f32(H))
        add_dense(make_rand_matrix(rng, cfg["num_experts"], H, d_dt))
        add_dense(make_rand_matrix(rng, cfg["shared_inter_dim"], H, d_dt))
        add_dense(make_rand_matrix(rng, cfg["shared_inter_dim"], H, d_dt))
        add_dense(make_rand_matrix(rng, H, cfg["shared_inter_dim"], d_dt))
        add_dense(make_rand_matrix(rng, 1, H, d_dt))

    add_dense(make_ones_f32(H))               # final_norm
    add_dense(make_rand_matrix(rng, V, H, d_dt))  # lm_head

    # 3. Build Engram section
    engram = bytearray()
    def add_engram(blob: bytes) -> None:
        align16(engram)
        engram.extend(blob)

    add_engram(make_rand_matrix(rng, cfg["engram_table_size"], cfg["engram_dim"], e_dt))
    add_engram(make_rand_matrix(rng, H, cfg["engram_dim"], d_dt))
    add_engram(make_ones_f32(H))

    # 4. Build Routed Experts + Index
    experts_blob = bytearray()
    expert_entries = []
    for l in range(cfg["num_layers"]):
        for e in range(cfg["num_experts"]):
            align16(experts_blob)
            rel_off = len(experts_blob)
            g = make_rand_matrix(rng, cfg["moe_inter_dim"], H, e_dt)
            u = make_rand_matrix(rng, cfg["moe_inter_dim"], H, e_dt)
            d = make_rand_matrix(rng, H, cfg["moe_inter_dim"], e_dt)
            experts_blob.extend(g)
            experts_blob.extend(u)
            experts_blob.extend(d)
            expert_entries.append((l, e, rel_off, len(g) + len(u) + len(d), len(g), len(u), len(d), e_dt, 0))

    # Pack QPixModelConfig (must match C struct layout exactly!)
    cfg_struct = struct.pack(
        "<17Iff7I",
        cfg["profile_id"],
        cfg["vocab_size"],
        cfg["hidden_dim"],
        cfg["num_layers"],
        cfg["deltanet_ratio"],
        cfg["qsa_q_heads"],
        cfg["qsa_kv_heads"],
        cfg["head_dim"],
        cfg["qsa_local_window"],
        cfg["qsa_sparse_topk"],
        cfg["deltanet_heads"],
        cfg["deltanet_head_dim"],
        cfg["num_experts"],
        cfg["top_k_experts"],
        cfg["moe_inter_dim"],
        cfg["shared_inter_dim"],
        cfg["max_seq_len"],
        cfg["rope_theta"],
        cfg["rms_norm_eps"],
        cfg["engram_layer"],
        cfg["engram_table_size"],
        cfg["engram_dim"],
        cfg["engram_mode"],
        cfg["dense_dtype"],
        cfg["expert_dtype"],
        cfg["kv_dtype"],
    )

    # Header size calculation: 8 + 4 + 4 + len(cfg_struct) + 14*8
    header_size = 16 + len(cfg_struct) + 14 * 8
    header_padded = (header_size + 15) & ~15

    tok_off = header_padded
    dense_off = (tok_off + len(tok_bytes) + 15) & ~15
    engram_off = (dense_off + len(dense) + 15) & ~15
    idx_off = (engram_off + len(engram) + 15) & ~15
    idx_entry_size = struct.calcsize("<IIQIIIIII")
    idx_bytes = len(expert_entries) * idx_entry_size
    exp_off = (idx_off + idx_bytes + 15) & ~15

    header = bytearray()
    header.extend(QPIX_MAGIC)
    header.extend(struct.pack("<II", QPIX_FORMAT_VERSION, 0))
    header.extend(cfg_struct)
    header.extend(struct.pack(
        "<14Q",
        tok_off, len(tok_bytes),
        dense_off, len(dense),
        idx_off, len(expert_entries),
        exp_off, len(experts_blob),
        engram_off, len(engram),
        0, 0, 0, 0
    ))
    align16(header)

    idx_blob = bytearray()
    for (l, e, rel_off, tot, gb, ub, db, dt, res) in expert_entries:
        idx_blob.extend(struct.pack("<IIQIIIIII", l, e, exp_off + rel_off, tot, gb, ub, db, dt, res))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.seek(tok_off);    f.write(tok_bytes)
        f.seek(dense_off);  f.write(dense)
        f.seek(engram_off); f.write(engram)
        f.seek(idx_off);    f.write(idx_blob)
        f.seek(exp_off);    f.write(experts_blob)

    total_kb = os.path.getsize(out_path) / 1024.0
    print(f"[generate_test_model] Wrote {out_path} ({total_kb:.1f} KB, {len(expert_entries)} MoE experts)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/tiny_qwen4.qpix", help="Output .qpix path")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    generate_tiny_qpix(args.out, args.seed)
