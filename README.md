<p align="center">
  <img src="assets/qai-logo.png" width="140" alt="Q AI Logo" />
</p>

# QAI-P11 — Pure C11 LLM Engine & On-Device Qwen4-35B-A3B App for Google Pixel 11 Pro (16 GB RAM + Tensor G6 TPU/NPU)

**QAI-P11** (formerly QPixelAI) is a zero-dependency C11 large language model inference engine and Android app built around the **Qwen4-35B-A3B** hybrid architecture, engineered specifically for the **Google Pixel 11 Pro (16 GB LPDDR5X RAM, Tensor G6 TPU/NPU, UFS 4.0)** with a built-in **OpenAI-compatible HTTP API endpoint** (with optional Bearer API key auth and SSE streaming).

For the **Samsung Galaxy S25 (Qualcomm Snapdragon 8 Elite)** fork, see [`github.com/badmark/QAI-S25`](https://github.com/badmark/QAI-S25).

---

## Why Qwen4-35B-A3B Requires Modification for a 16 GB Pixel 11 Pro

Unmodified **Qwen4-35B-A3B** totals **~56B parameters** (~112 GB in BF16):
- **35B Decoder Backbone**: 40 layers in a **3:1 hybrid mix** (30 **Gated DeltaNet** linear-attention layers + 10 **Qwen Sparse Attention (QSA)** layers with 16Q / 2KV GQA), 256 routed experts (top-8 active) + 1 shared expert, `hidden_dim = 2048`, `vocab_size = 248,320`.
- **20.5B Engram Table** (Layer-2 N-gram lookup table).
- **0.45B Vision Tower** + **2B Multi-Token Prediction (MTP)** head.

On a 16 GB Pixel 11 Pro, Android OS + AICore + system services leave **~9.5–10 GB** of usable app RAM. QPixelAI makes Qwen4-35B-A3B fit and run fast via five architectural & runtime adjustments:

1. **Modular Stripping / Engram Offload**: Strips the Vision Tower and MTP head for text-only mobile inference and disables (or `mmap`-streams) the 20.5B Engram table, saving **~41 GB BF16 / ~10+ GB INT4**.
2. **Mixed-Precision Block Quantization**:
   - `Q4_0` (4.5 bits/weight) / `Q8_0` (8.5 bits/weight) for dense attention, Gated DeltaNet, shared experts, embeddings, and LM head.
   - `Q2_K` (2.5 bits/weight) for the 256 routed MoE experts (~10 GB total on UFS 4.0 flash).
3. **16 GB RAM-Bounded LRU MoE Expert Cache (`qpixel_expert_cache.c`)**:
   - Pins dense weights + shared experts + DeltaNet states + QSA KV cache in RAM.
   - Demand-pages cold routed experts from UFS 4.0 via `pread()` + `posix_fadvise(POSIX_FADV_WILLNEED)` while keeping hot experts resident in a strictly bounded RAM LRU cache (reusing evicted 16-byte-aligned buffers with zero malloc churn).
4. **O(1) Linear-Attention State + Quantized QSA KV Cache**:
   - 30 of 40 layers are **Gated DeltaNet** with constant-size recurrent state `S[H][D][D]` (zero KV growth with context length).
   - Only 10 layers use **QSA** (2 KV heads, quantized `Q8_0`), keeping even a 32K context under ~200 MB.
5. **Heterogeneous Tensor G6 TPU/NPU + ARMv9 CPU Execution (`qpixel_backend_npu_litert.c`)**:
   - Dynamically loads Google's **LiteRT NPU C API** (`libLiteRtRuntimeCApi.so` / `litert-npu-runtime-google-tensor`) via `dlopen()` on Android to offload dense INT8/INT4 GEMV projections (DeltaNet QKV, QSA QKV, Shared Expert, Routed Experts, LM Head) to the **Tensor G6 TPU/NPU**.
   - Runs dynamic MoE Top-K routing, DeltaNet recurrence, QSA compressed-index sparse selection, RoPE, RMSNorm, and sampling on the **ARMv9 CPU (NEON + DotProd)**.

---

## Deployment Profiles for Pixel 11 Pro (16 GB RAM)

| Profile | Routed Experts | Active Top-K | Dense / Expert Quant | Mode | Fits 16 GB Pixel 11 Pro? |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `stream` | 256 (full) | 8 | `Q4_0` / `Q2_K` | ~9.5 GB RAM (LRU Expert Cache + UFS 4.0 streaming) | **Yes** |
| `pruned` | 96 (pruned) | 6 | `Q4_0` / `Q4_0` | 100% RAM-resident (~8.5 GB RAM, zero flash stalls) | **Yes** |
| `turbo` | 64 (pruned) | 4 | `Q4_0` / `Q4_0` | 100% RAM-resident (~6.1 GB RAM, max tok/s) | **Yes** |

Run `./build/qpixel_cli --plan all` to inspect the exact byte-for-byte RAM & disk breakdown.

---

## Quick Start (Linux Build, Test & Demo)

```bash
make test
make run-demo
```

## Building & Installing on Pixel 11 Pro (Android ARM64 + Tensor G6 NPU)

### Option A: Installable Android APK (Recommended)

The `android/` project wraps the pure C11 `libqpixel` engine into `libqpixel_jni.so` (`arm64-v8a`) with an interactive chat UI, Pixel 11 Pro 16 GB RAM telemetry, and `.qpix` file picker:

```bash
# Requires Android SDK (API 35) + NDK + CMake 3.22.1 installed (or open android/ in Android Studio)
./scripts/build_apk.sh

# Install the APK onto your Pixel 11 Pro
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
```

You can also open `/home/mark/Projects/QPixelAI/android` directly in **Android Studio** and click **Run** on your Pixel 11 Pro.

### Option B: Standalone Native CLI via ADB Shell

```bash
# 1. Cross-compile native binary for Pixel 11 Pro (arm64-v8a, API 35+, NEON DotProd + LiteRT)
export ANDROID_NDK_HOME=/path/to/android-ndk-r27
./scripts/build_android_pixel11.sh

# 2. Emit Tensor G6 LiteRT AOT compilation manifest & convert Qwen4-35B-A3B
python3 tools/convert_qwen4_to_qpix.py --profile stream --out build/qwen4_pixel11_stream.qpix --manifest-only

# 3. Push binary & model to Pixel 11 Pro via ADB and run
./scripts/deploy_pixel11_adb.sh build-android-pixel11/qpixel_cli build/qwen4_pixel11_stream.qpix
```
