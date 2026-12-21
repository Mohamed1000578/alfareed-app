#!/usr/bin/env bash
# Run the bundle's own MenuScreensAndroidTest and pull the pictures it wrote.
# The class name is discovered from the built test APK, so a rename in the bundle does not break this.
set -uo pipefail

OUT="${OUT:-../ci-results/screens}"
mkdir -p "$OUT"
PKG=com.alfareed.app
APK="${APK:-app/build/outputs/apk/debug/app-debug.apk}"

adb install -r "$APK" || echo "INSTALL FAILED (continuing)"

echo "== build the test APK"
./gradlew --no-daemon -PalfareedX86 assembleDebugAndroidTest 2>&1 | tail -25
TAPK=$(find app/build/outputs/apk/androidTest -name '*.apk' 2>/dev/null | head -1)
echo "TEST APK: ${TAPK:-none}"
if [ -z "${TAPK:-}" ]; then echo "NO TEST APK"; exit 1; fi

CLASSES=$(unzip -l "$TAPK" 2>/dev/null | grep -o 'com/[A-Za-z0-9_/]*MenuScreens[A-Za-z0-9_]*\.class' | sed 's#/#.#g; s#\.class$##' | sort -u)
echo "MENUSCREEN CLASSES:"
echo "$CLASSES"
if [ -z "$CLASSES" ]; then
  echo "MENUSHOT missing=MenuScreensAndroidTest-not-in-bundle"
  echo "all test classes in the APK:"
  unzip -l "$TAPK" 2>/dev/null | grep -o 'com/[A-Za-z0-9_/]*Test\.class' | sed 's#/#.#g; s#\.class$##' | sort -u | head -40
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
