#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "================================================================"
echo " QAI Automated End-to-End Test Suite"
echo "================================================================"

echo ""
echo "[1/4] Running C11 Engine Unit & Integration Tests..."
make test

echo ""
echo "[2/4] Running Java E2E Tests (ImageGen selection, HTTP download, OpenAiServer, RAM sizing)..."
ANDROID_JAR="$ROOT_DIR/build-android-pixel11/sdk/android.jar"
TEST_CLS="$ROOT_DIR/build/e2e_java_classes"
rm -rf "$TEST_CLS" && mkdir -p "$TEST_CLS"

javac --release 17 -cp "$ANDROID_JAR" -d "$TEST_CLS" \
    tests/java/org/json/JSONObject.java \
    tests/java/org/json/JSONArray.java \
    android/app/src/main/java/com/qpixelai/app/Qwen4Tokenizer.java \
    android/app/src/main/java/com/qpixelai/app/Qwen4VisionRuntime.java \
    android/app/src/main/java/com/qpixelai/app/Qwen4Runtime.java \
    android/app/src/main/java/com/qpixelai/app/DeviceToolExecutor.java \
    android/app/src/main/java/com/qpixelai/app/ImageGenRuntime.java \
    android/app/src/main/java/com/qpixelai/app/ChatExporter.java \
    android/app/src/main/java/com/qpixelai/app/ApkContentProvider.java \
    android/app/src/main/java/com/qpixelai/app/WearInstaller.java \
    android/app/src/main/java/com/qpixelai/app/OpenAiServer.java \
    tests/java/QaiE2eTest.java

java -cp "$TEST_CLS:$ANDROID_JAR" QaiE2eTest

echo ""
echo "[3/4] Building & Verifying APK Structure and Manifest..."
APK="$ROOT_DIR/build-android-pixel11/QAI-P11-arm64.apk"
if [ -f "$ROOT_DIR/scripts/build_apk_s25.sh" ] && git branch --show-current | grep -q "s25"; then
    ./scripts/build_apk_s25.sh
    APK="$ROOT_DIR/build-android-s25/QAI-S25-arm64.apk"
else
    ./scripts/build_apk.sh
fi

echo ""
echo "[4/4] Inspecting APK binaries, icons, and VoiceInteractionService manifest..."
APK_LIST="$(unzip -l "$APK")"
for req in "lib/arm64-v8a/libqpixel_jni.so" "lib/arm64-v8a/libqwen4_nord.so" "lib/arm64-v8a/libqai_vision.so" "lib/arm64-v8a/libqai_sd.so" "assets/qwen4_vocab.json.gz" "assets/QAI-WearOS.apk" "ic_launcher.png" "qai_logo.png" "voice_interaction_service.xml"; do
    echo "$APK_LIST" | grep -q "$req" || { echo "[FAIL] Missing $req in $APK"; exit 1; }
    echo "  ✓ Verified in APK: $req"
done

BT_DIR="$(ls -d /opt/android-sdk/build-tools/* 2>/dev/null | sort -V | tail -n 1)"
MANIFEST_DUMP="$("$BT_DIR/aapt2" dump xmltree "$APK" --file AndroidManifest.xml)"
for perm in "MANAGE_EXTERNAL_STORAGE" "RECORD_AUDIO" "INTERNET" "BIND_VOICE_INTERACTION" "android.intent.action.ASSIST"; do
    echo "$MANIFEST_DUMP" | grep -q "$perm" || { echo "[FAIL] Missing $perm in AndroidManifest.xml"; exit 1; }
    echo "  ✓ Verified in Manifest: $perm"
done

echo ""
echo "================================================================"
echo " ALL E2E TESTS PASSED!"
echo "================================================================"
