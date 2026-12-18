#!/usr/bin/env bash
set -euo pipefail

# Cross-compile QPixelAI for Google Pixel 11 Pro (Tensor G6, arm64-v8a, Android API 35+)
NDK="${ANDROID_NDK_HOME:-${ANDROID_HOME:-/opt/android-sdk}/ndk/27.0.12077973}"
if [ ! -d "$NDK" ]; then
    echo "[Error] Android NDK not found at '$NDK'. Set ANDROID_NDK_HOME to your NDK directory."
    exit 1
fi

BUILD_DIR="build-android-pixel11"
cmake -S . -B "$BUILD_DIR" \
    -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-35 \
    -DCMAKE_BUILD_TYPE=Release

cmake --build "$BUILD_DIR" --target qpixel_cli test_qpixel
echo "[QPixelAI] Built Pixel 11 Pro arm64-v8a binary: $BUILD_DIR/qpixel_cli"
