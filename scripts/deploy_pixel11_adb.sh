#!/usr/bin/env bash
set -euo pipefail

# Deploy QPixelAI binary and .qpix model to a connected Pixel 11 Pro via ADB
BIN="${1:-build-android-pixel11/qpixel_cli}"
MODEL="${2:-build/qwen4_pixel11_stream.qpix}"
REMOTE_DIR="/data/local/tmp/qpixelai"

if [ ! -f "$BIN" ]; then
    echo "[Error] Binary not found: $BIN (run scripts/build_android_pixel11.sh first)"
    exit 1
fi

adb wait-for-device
adb shell "mkdir -p $REMOTE_DIR"
adb push "$BIN" "$REMOTE_DIR/qpixel_cli"
adb shell "chmod +x $REMOTE_DIR/qpixel_cli"

if [ -f "$MODEL" ]; then
    adb push "$MODEL" "$REMOTE_DIR/model.qpix"
    echo "[QPixelAI] Running on Pixel 11 Pro (16 GB RAM budget + Tensor G6 NPU)..."
    adb shell "cd $REMOTE_DIR && ./qpixel_cli --model model.qpix --backend auto --ram-mb 9728 --tokens 64 --prompt 'Hello Pixel 11 Pro'"
else
    echo "[QPixelAI] Model '$MODEL' not provided; printing Pixel 11 Pro memory plan on device..."
    adb shell "cd $REMOTE_DIR && ./qpixel_cli --plan all"
fi
