#!/usr/bin/env bash
set -euo pipefail

# Build the standalone Wear OS companion watch APK (`QAI-WearOS.apk`)
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT_DIR/build-android-wear"
WORK="$OUT_DIR/work"
SDK_DIR="${ANDROID_HOME:-/opt/android-sdk}"
BT_DIR="$(ls -d "$SDK_DIR"/build-tools/* 2>/dev/null | sort -V | tail -n 1)"
ANDROID_JAR="$ROOT_DIR/build-android-pixel11/sdk/android.jar"

rm -rf "$WORK"
mkdir -p "$WORK/gen" "$WORK/classes" "$WORK/dex" "$OUT_DIR"

sed 's/<manifest /<manifest package="com.qai.wear" /' \
    "$ROOT_DIR/wear/src/main/AndroidManifest.xml" > "$WORK/AndroidManifest.xml"

"$BT_DIR/aapt2" compile --dir "$ROOT_DIR/android/app/src/main/res" -o "$WORK/res.zip"
"$BT_DIR/aapt2" link \
    -I "$ANDROID_JAR" \
    --manifest "$WORK/AndroidManifest.xml" \
    --min-sdk-version 30 \
    --target-sdk-version 35 \
    --version-code 2 \
    --version-name 2.3.0-wear \
    --java "$WORK/gen" \
    -o "$WORK/unsigned.apk" \
    "$WORK/res.zip"

javac --release 17 -cp "$ANDROID_JAR" -d "$WORK/classes" \
    "$WORK/gen/com/qai/wear/R.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiFaceView.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiIconView.java" \
    "$ROOT_DIR/android/app/src/main/java/com/qpixelai/app/QaiVoiceManager.java" \
    "$ROOT_DIR/wear/src/main/java/com/qai/wear/WearMainActivity.java"

"$BT_DIR/d8" --min-api 30 --lib "$ANDROID_JAR" --output "$WORK/dex" \
    $(find "$WORK/classes" -name "*.class")

cp "$WORK/dex/classes.dex" "$WORK/classes.dex"
(cd "$WORK" && zip -q -u unsigned.apk classes.dex)

ALIGNED="$WORK/aligned.apk"
FINAL="$OUT_DIR/QAI-WearOS.apk"
"$BT_DIR/zipalign" -f -p 4 "$WORK/unsigned.apk" "$ALIGNED"

KEYSTORE="$OUT_DIR/debug.keystore"
if [ ! -f "$KEYSTORE" ]; then
    keytool -genkeypair -v -keystore "$KEYSTORE" -storepass android -alias androiddebugkey \
        -keypass android -keyalg RSA -keysize 2048 -validity 10000 \
        -dname "CN=QAI Wear Debug,O=QAI,C=US" >/dev/null 2>&1
fi

"$BT_DIR/apksigner" sign --ks "$KEYSTORE" --ks-pass pass:android --key-pass pass:android \
    --out "$FINAL" "$ALIGNED"
"$BT_DIR/apksigner" verify "$FINAL"

echo "[QAI-WearOS] Signed Wear OS APK ready: $FINAL ($(du -h "$FINAL" | cut -f1))"
