#!/usr/bin/env bash
# Run the bundle's own MenuScreensAndroidTest and pull the pictures it wrote.
# The class name is discovered from the built test APK, so a rename in the bundle does not break this.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
cd "$ROOT/project" 2>/dev/null || cd "$ROOT"
echo "PWD=$(pwd)"
PKG=com.alfareed.app
APK="${APK:-$(find . -path '*outputs/apk/debug/*' -name '*.apk' ! -name '*androidTest*' | head -1)}"
echo "APK=${APK:-none}"
OUT="${OUT:-$ROOT/ci-results/screens}"
mkdir -p "$OUT"

adb install -r "$APK" || echo "INSTALL FAILED (continuing)"

echo "== build the test APK"
./gradlew --no-daemon -PalfareedX86 assembleDebugAndroidTest 2>&1 | tail -25
TAPK=$(find app/build/outputs/apk/androidTest -name '*.apk' 2>/dev/null | head -1)
echo "TEST APK: ${TAPK:-none}"
if [ -z "${TAPK:-}" ]; then echo "NO TEST APK"; exit 1; fi

echo "== androidTest sources in this bundle"
find app/src/androidTest -type f \( -name '*.kt' -o -name '*.java' \) 2>/dev/null | sort

# the class name is read from the source, not guessed: APKs hold dex, not .class files
CLASSES=""
for f in $(grep -rl 'MenuScreens' app/src/androidTest 2>/dev/null); do
  pkg=$(grep -m1 -oP '^\s*package\s+\K[A-Za-z0-9_.]+' "$f")
  cls=$(basename "$f" | sed 's/\.[a-z]*$//')
  CLASSES="$CLASSES $pkg.$cls"
done
CLASSES=$(echo "$CLASSES" | tr ' ' '\n' | sed '/^$/d' | sort -u)
echo "MENUSCREEN CLASSES:"
echo "$CLASSES"
if [ -z "$CLASSES" ]; then
  echo "MENUSHOT missing=no MenuScreens test source in this bundle"
fi

for C in $CLASSES; do
  echo "== running $C"
  ./gradlew --no-daemon -PalfareedX86 connectedDebugAndroidTest \
    -Pandroid.testInstrumentationRunnerArguments.class="$C" 2>&1 | tee "/tmp/test-$C.log" | tail -40
  echo "== MENUSHOT lines from $C"
  grep -a 'MENUSHOT' "/tmp/test-$C.log" || echo "no MENUSHOT lines in the log"
done

echo "== pull the pictures"
adb shell ls -l /sdcard/Download/alfareed-shots 2>&1 | head -30
adb pull /sdcard/Download/alfareed-shots "$OUT/shots" 2>&1 | tail -5
find "$OUT" -type f | sort
