<p align="center">
  <img src="assets/qai-logo.png" width="140" alt="Q AI Logo" />
</p>

# Q AI — Unified On-Device Qwen4-35B-A3B Assistant & Cluster Engine

**Q AI** (`badmark/QAI`) is a zero-root, privacy-first **on-device AI assistant** and pure **C11 LLM engine** built around **Qwen4-35B-A3B**. A single codebase automatically detects your hardware at runtime via `QaiDeviceProfile` and tunes memory, CPU affinity, and NPU library bindings for:

| Device Profile | SoC | RAM | NPU / Acceleration | Hot Experts |
| :--- | :--- | :--- | :--- | :--- |
| **Google Pixel 11 Pro** (`p11`) | Tensor G6 | 16 GB | EdgeTPU / LiteRT + ARMv9 NEON | `48–96` |
| **Google Pixel 9 Pro** (`p9`) | Tensor G4 | 16 GB | EdgeTPU / LiteRT + NEON/i8mm | `48–96` |
| **Samsung Galaxy S25** (`s25`) | Snapdragon 8 Elite | 12 GB | Hexagon HTP / QNN + Oryon V2 i8mm | `24–64` |
| **Samsung Galaxy S24** (`s24`) | Snapdragon 8 Gen 3 | 8 GB | Hexagon HTP / QNN + NEON/i8mm | `16–32` |
| **Generic ARM64 Android** (`universal`) | ARMv8.2+ / ARMv9 | Auto | Auto-scaled from `MemTotal` | Auto |

> Earlier device-specific repos (`badmark/QAI-P11`, `badmark/QAI-P9`, `badmark/QAI-S25`) are archived and unified here.

---

## What's New in v2.4.0

- **Single Unified Codebase (`QaiDeviceProfile.java`):** Automatic runtime detection of model, SoC, RAM, LMKD-safe expert cache ceiling, and optional CPU pinning.
- **Minimalist Eyes-to-Wave UI (`QaiFaceView.java`):** Expressive OLED blinking eyes that react to live microphone amplitude while listening, morph smoothly into a flowing multi-harmonic thinking wave during inference, and smile while speaking.
- **Custom Vector Icons (`QaiIconView.java`):** Crisp Canvas-drawn geometric icons throughout the app and Wear OS companion (zero emojis).
- **Slide-Out Side Menu & Auto-Load:** All controls tucked cleanly into a slide-out drawer. **Load model on app startup** defaults to **ON**, with an optional **Launch at device boot** (`BootReceiver`) toggle.
- **Multi-Voice AI Selector (`QaiVoiceManager.java`):** 5 curated AI voice personalities (**Nova**, **Aria**, **Sage**, **Atlas**, **Echo**) plus all installed on-device/network TTS voices with instant spoken preview on both phone and watch.
- **Local Device Clustering (`QaiClusterManager.java`):** Auto-discovers sibling Q AI devices over `_qai._tcp.`, filters self across all network interfaces using a persistent `node_id`, supports manual `IP:Port` pairing, round-robin prompt spreading, live **Workload & Memory Spread** panel, and cleartext LAN HTTP (`/v1/cluster/status`, `/v1/cluster/ping`, `/v1/cluster/infer`).
- **C11 TCP Pipeline-Parallel Layer Sharding (`qpixel_cluster.h` / `qpixel_cluster.c`):** Open-source C11 binary wire protocol (`QPIX` v1, `TCP_NODELAY`) for splitting layers `[0..L1] → [L1..L2] → ...` across multiple nodes. Verified with **bit-exact parity** (`max_logit_diff = 0.00e+00`) in our 3-node loopback test.
- **Updated Wear OS Companion (`2.3.0-wear`):** Matches the phone eyes-to-wave UI, custom vector icons, and **AI Voice** presets.

---

## Core Capabilities

- **On-Device Qwen4-35B-A3B** (`libqwen4_nord.so`, resident ARM64 engine) + real byte-level BPE tokenizer (`assets/qwen4_vocab.json.gz`).
- **Multimodal Vision** (`libqai_vision.so` + `mmproj-qwen4.gguf` + `vocab-qwen4.gguf`): attach photos and ask questions locally.
- **Offline CPU Image Generation** (`libqai_sd.so` / `stable-diffusion.cpp`): choose **SDXS-512** (683 MB, 1-step) or **SD-Turbo** (1.85 GB, 4-step) with persistent selection, Download/Cancel, and auto-save folder.
- **13 On-Device Tool Actions** (`DeviceToolExecutor.java`): flashlight, alarms/timers, volume, battery/RAM vitals, apps, web search, notes, calls, SMS, and image generation.
- **Default Digital Assistant** (`VoiceInteractionService`): selectable over Gemini in Android Settings.
- **OpenAI-Compatible Local HTTP API** (`OpenAiServer.java`): `/health`, `/v1/models`, `/v1/chat/completions` (SSE + JSON + base64 Vision), `/v1/images/generations`, `/v1/wear/*`, `/v1/cluster/*`, and `/wear/QAI-WearOS.apk`, with optional Bearer API key.
- **Chat Exports:** Markdown (`.md`) and PDF (`.pdf`) with configurable save folders.

---

## Quick Install (From Release APKs)

1. Download the APK for your device from [Releases](https://github.com/badmark/QAI/releases):
   - **Pixel 11 Pro / Generic ARM64:** `QAI-P11-arm64.apk` (`com.qpixelai.app`)
   - **Pixel 9 Pro:** `QAI-P9-arm64.apk` (`com.qp9ai.app`)
   - **Galaxy S25:** `QAI-S25-arm64.apk` (`com.qs25ai.app`)
   - **Wear OS Watch:** `QAI-WearOS.apk` (also bundled inside every phone APK)
2. Install via ADB:
   ```bash
   adb install -r QAI-P11-arm64.apk
   ```
3. Copy your `qwen4-pack` (23 GB) to `/sdcard/Download/QPixelAI/qwen4-pack/` on each phone.
4. Open **Q AI**, grant **All Files Access** — Qwen4-35B-A3B will auto-load on startup.

---

## Device Clustering Guide

1. Put all phones (e.g., **Pixel 11 Pro + Pixel 9 Pro + Galaxy S25**) on the same Wi-Fi network or hotspot.
2. On each phone, open the side menu → **Device Cluster** → tap **Start Bridge**.
3. Peers auto-discover via `_qai._tcp.` (or add any peer manually via `IP:8080`).
4. Toggle **Spread prompts across loaded peers** ON to distribute prompts round-robin across every loaded phone and watch the live **Workload & Memory Spread** panel update with RAM, expert share, requests, tokens, and `tok/s`.

> **Note:** HTTP peer clustering with the precompiled `nord-r13` binary performs **load-balanced / round-robin / concurrent** scaling (single-stream TPS = fastest single phone). True single-stream layer splitting is implemented in our open-source C11 engine (`src/qpixel_cluster.c`).

---

## Build & Test From Source

```bash
# Run C11 engine tests (including 3-node TCP pipeline-parallel parity test)
make test

# Run full E2E suite (C11 + Java + APK verification)
./tests/e2e_test.sh

# Build Wear OS companion APK
./scripts/build_wear_apk.sh

# Build phone APKs from the single unified source tree
./scripts/build_apk.sh            # universal / Pixel 11 Pro (com.qpixelai.app)
./scripts/build_apk.sh p9         # Pixel 9 Pro (com.qp9ai.app)
./scripts/build_apk.sh s25        # Galaxy S25 (com.qs25ai.app)
./scripts/build_apk.sh s24        # Galaxy S24 (com.qs24ai.app)
```
