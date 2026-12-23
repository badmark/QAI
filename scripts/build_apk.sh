#!/usr/bin/env bash
set -euo pipefail

# Build a signed, installable QAI Android APK (arm64-v8a)
# Supports unified runtime auto-detection (default) or device-specific package targets:
#   ./scripts/build_apk.sh [universal|p11|p9|s25|s24]
TARGET="${1:-universal}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$TARGET" in
    p11)       APP_PKG="com.qpixelai.app"; ARCH_FLAGS="-march=armv8.2-a+dotprod+fp16";      VER_NAME="2.4.0-p11"; OUT_DIR="$ROOT_DIR/build-android-pixel11"; APK_NAME="QAI-P11-arm64.apk" ;;
    p9)        APP_PKG="com.qp9ai.app";    ARCH_FLAGS="-march=armv8.2-a+dotprod+fp16+i8mm"; VER_NAME="2.4.0-p9";  OUT_DIR="$ROOT_DIR/build-android-pixel9";  APK_NAME="QAI-P9-arm64.apk" ;;
    s25)       APP_PKG="com.qs25ai.app";   ARCH_FLAGS="-march=armv8.2-a+dotprod+fp16+i8mm"; VER_NAME="2.4.0-s25"; OUT_DIR="$ROOT_DIR/build-android-s25";     APK_NAME="QAI-S25-arm64.apk" ;;
    s24)       APP_PKG="com.qs24ai.app";   ARCH_FLAGS="-march=armv8.2-a+dotprod+fp16+i8mm"; VER_NAME="2.4.0-s24"; OUT_DIR="$ROOT_DIR/build-android-s24";     APK_NAME="QAI-S24-arm64.apk" ;;
    universal) APP_PKG="com.qpixelai.app"; ARCH_FLAGS="-march=armv8.2-a+dotprod+fp16";      VER_NAME="2.4.0";     OUT_DIR="$ROOT_DIR/build-android-pixel11"; APK_NAME="QAI-P11-arm64.apk" ;;
    *) echo "Usage: $0 [universal|p11|p9|s25|s24]"; exit 1 ;;
esac
APK_WORK="$OUT_DIR/apk_work"
SDK_DIR="${ANDROID_HOME:-/opt/android-sdk}"
NDK_DIR="${ANDROID_NDK_HOME:-/opt/android-ndk}"
BT_DIR="$(ls -d "$SDK_DIR"/build-tools/* 2>/dev/null | sort -V | tail -n 1)"
ANDROID_JAR="$ROOT_DIR/build-android-pixel11/sdk/android.jar"

if [ ! -f "$ANDROID_JAR" ]; then
    ANDROID_JAR="$(find "$SDK_DIR/platforms" -name android.jar 2>/dev/null | sort -V | tail -n 1 || true)"
fi
if [ ! -f "$ANDROID_JAR" ]; then
    echo "[Error] android.jar not found at $OUT_DIR/sdk/android.jar"
    exit 1
fi
if [ -z "$BT_DIR" ] || [ ! -x "$BT_DIR/aapt2" ]; then
    echo "[Error] Android build-tools not found under $SDK_DIR/build-tools"
    exit 1
fi

CLANG="$NDK_DIR/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang"
if [ ! -x "$CLANG" ]; then
    echo "[Error] NDK ARM64 clang not found at $CLANG"
    exit 1
fi

rm -rf "$APK_WORK"
mkdir -p "$OUT_DIR/lib/arm64-v8a" "$APK_WORK/gen" "$APK_WORK/classes" "$APK_WORK/dex" "$ROOT_DIR/android/app/src/main/assets"

# 1. Stage real Qwen4-35B-A3B engine binary, stable-diffusion.cpp binary & BPE vocab
NORD_SRC="${QWEN4_PACK_DIR:-$HOME/tmp/qwen4-pack}/nord-r13"
VIS_SRC="${QWEN4_PACK_DIR:-$HOME/tmp/qwen4-pack}/nordvis-android"
SD_SRC="$ROOT_DIR/build/sd-android-arm64/bin/sd-cli"
VOCAB_SRC="${QWEN4_VOCAB_PATH:-$HOME/tmp/qwen4-phone/phone/chat/vocab.json.gz}"
WEAR_APK_SRC="$ROOT_DIR/build-android-wear/QAI-WearOS.apk"
if [ -f "$WEAR_APK_SRC" ]; then
    cp "$WEAR_APK_SRC" "$ROOT_DIR/android/app/src/main/assets/QAI-WearOS.apk"
fi
if [ -f "$NORD_SRC" ]; then
    cp "$NORD_SRC" "$OUT_DIR/lib/arm64-v8a/libqwen4_nord.so"
    chmod 755 "$OUT_DIR/lib/arm64-v8a/libqwen4_nord.so"
fi
if [ -f "$VIS_SRC" ]; then
    cp "$VIS_SRC" "$OUT_DIR/lib/arm64-v8a/libqai_vision.so"
    chmod 755 "$OUT_DIR/lib/arm64-v8a/libqai_vision.so"
fi
if [ -f "$SD_SRC" ]; then
    cp "$SD_SRC" "$OUT_DIR/lib/arm64-v8a/libqai_sd.so"
    chmod 755 "$OUT_DIR/lib/arm64-v8a/libqai_sd.so"
fi
if [ -f "$VOCAB_SRC" ]; then
    cp "$VOCAB_SRC" "$ROOT_DIR/android/app/src/main/assets/qwen4_vocab.json.gz"
fi
rm -f "$ROOT_DIR/android/app/src/main/assets/tiny_qwen4.qpix"

# 2. Cross-compile libqpixel_jni.so (arm64-v8a)
echo "[QAI:$TARGET] Compiling libqpixel_jni.so ($ARCH_FLAGS)..."
"$CLANG" -std=c11 -O3 $ARCH_FLAGS -fPIC -shared -Wall -Wextra -Werror \
    -I"$ROOT_DIR/include" \
    "$ROOT_DIR/android/app/src/main/cpp/qpixel_jni.c" \
    "$ROOT_DIR/src/qpixel_config.c" \
    "$ROOT_DIR/src/qpixel_quant.c" \
    "$ROOT_DIR/src/qpixel_expert_cache.c" \
    "$ROOT_DIR/src/qpixel_backend_cpu.c" \
    "$ROOT_DIR/src/qpixel_backend_npu_litert.c" \
    "$ROOT_DIR/src/qpixel_loader.c" \
    "$ROOT_DIR/src/qpixel_model.c" \
    "$ROOT_DIR/src/qpixel_cluster.c" \
    "$ROOT_DIR/src/qpixel_tokenizer.c" \
    "$ROOT_DIR/src/qpixel_sampler.c" \
    -o "$OUT_DIR/lib/arm64-v8a/libqpixel_jni.so" -lm -ldl -llog

# 3. Compile Android resources with aapt2
PKG_PATH="${APP_PKG//./\/}"
sed "s/<manifest /<manifest package=\"$APP_PKG\" /" \
    "$ROOT_DIR/android/app/src/main/AndroidManifest.xml" > "$APK_WORK/AndroidManifest.xml"
sed -i 's/android:name="\.MainActivity"/android:name="com.qpixelai.app.MainActivity"/' "$APK_WORK/AndroidManifest.xml"
sed -i 's/android:name="\.QaiVoiceInteractionService"/android:name="com.qpixelai.app.QaiVoiceInteractionService"/' "$APK_WORK/AndroidManifest.xml"
sed -i 's/android:name="\.QaiVoiceInteractionSessionService"/android:name="com.qpixelai.app.QaiVoiceInteractionSessionService"/' "$APK_WORK/AndroidManifest.xml"
sed -i 's/android:name="\.QaiForegroundService"/android:name="com.qpixelai.app.QaiForegroundService"/' "$APK_WORK/AndroidManifest.xml"
sed -i 's/android:name="\.ApkContentProvider"/android:name="com.qpixelai.app.ApkContentProvider"/' "$APK_WORK/AndroidManifest.xml"
sed -i 's/android:name="\.BootReceiver"/android:name="com.qpixelai.app.BootReceiver"/' "$APK_WORK/AndroidManifest.xml"
sed -i "s/com\.qpixelai\.app\.apkprovider/${APP_PKG}.apkprovider/" "$APK_WORK/AndroidManifest.xml"

"$BT_DIR/aapt2" compile --dir "$ROOT_DIR/android/app/src/main/res" -o "$APK_WORK/res.zip"
"$BT_DIR/aapt2" link \
    -I "$ANDROID_JAR" \
    --manifest "$APK_WORK/AndroidManifest.xml" \
    --min-sdk-version 34 \
    --target-sdk-version 35 \
    --version-code 3 \
    --version-name "$VER_NAME" \
    --java "$APK_WORK/gen" \
    -A "$ROOT_DIR/android/app/src/main/assets" \
    -0 gz -0 apk \
    -o "$APK_WORK/unsigned.apk" \
    "$APK_WORK/res.zip"

# 4. Compile Java sources -> DEX
echo "[QAI:$TARGET] Compiling Java UI, QaiDeviceProfile, Cluster Manager & Qwen4Runtime..."
javac --release 17 -cp "$ANDROID_JAR" -d "$APK_WORK/classes" \
    "$APK_WORK/gen/$PKG_PATH/R.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiDeviceProfile.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiTheme.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiIconView.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiFaceView.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiVoiceManager.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiOrbView.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/BootReceiver.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QPixelEngine.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/Qwen4Tokenizer.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/Qwen4VisionRuntime.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/Qwen4Runtime.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/DeviceToolExecutor.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/ImageGenRuntime.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/ChatExporter.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/ApkContentProvider.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/WearInstaller.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/OpenAiServer.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiClusterManager.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiForegroundService.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiVoiceInteractionService.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiVoiceInteractionSessionService.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/MainActivity.java"

"$BT_DIR/d8" --min-api 34 --lib "$ANDROID_JAR" --output "$APK_WORK/dex" \
    $(find "$APK_WORK/classes" -name "*.class")

# 5. Package classes.dex + ARM64 native libraries into APK
cp "$APK_WORK/dex/classes.dex" "$APK_WORK/classes.dex"
(cd "$APK_WORK" && zip -q -u unsigned.apk classes.dex)
SO_LIST="lib/arm64-v8a/libqpixel_jni.so lib/arm64-v8a/libqwen4_nord.so"
[ -f "$OUT_DIR/lib/arm64-v8a/libqai_vision.so" ] && SO_LIST="$SO_LIST lib/arm64-v8a/libqai_vision.so"
[ -f "$OUT_DIR/lib/arm64-v8a/libqai_sd.so" ] && SO_LIST="$SO_LIST lib/arm64-v8a/libqai_sd.so"
(cd "$OUT_DIR" && zip -q -0 -u "$APK_WORK/unsigned.apk" $SO_LIST)

# 6. Align & Sign
ALIGNED_APK="$APK_WORK/aligned.apk"
FINAL_APK="$OUT_DIR/$APK_NAME"
"$BT_DIR/zipalign" -f -p 4 "$APK_WORK/unsigned.apk" "$ALIGNED_APK"

KEYSTORE="$OUT_DIR/debug.keystore"
if [ ! -f "$KEYSTORE" ]; then
    keytool -genkeypair -v -keystore "$KEYSTORE" -storepass android -alias androiddebugkey \
        -keypass android -keyalg RSA -keysize 2048 -validity 10000 \
        -dname "CN=QPixelAI Debug,O=QPixelAI,C=US" >/dev/null 2>&1
fi

"$BT_DIR/apksigner" sign --ks "$KEYSTORE" --ks-pass pass:android --key-pass pass:android \
    --out "$FINAL_APK" "$ALIGNED_APK"
"$BT_DIR/apksigner" verify "$FINAL_APK"

echo "[QAI:$TARGET] Signed APK ready: $FINAL_APK ($(du -h "$FINAL_APK" | cut -f1))"
