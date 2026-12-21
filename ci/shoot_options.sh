#!/usr/bin/env bash
# Open the app, open «قائمة الخيارات», and photograph it and each of its screens.
#
# Runs inside the emulator action, so the device is alive. Every screenshot is written to
# ci-results/screens with a name that says which screen it is. If a control cannot be found the
# script says which one and stops; it never substitutes a guess for a picture.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
cd "$ROOT/project" 2>/dev/null || cd "$ROOT"
echo "PWD=$(pwd)"
echo "APK candidates:"
find . -path '*outputs/apk/debug/*' -name '*.apk' 2>/dev/null | head -10
PKG=com.alfareed.app
APK="${APK:-$(find . -path '*outputs/apk/debug/*' -name '*.apk' ! -name '*androidTest*' | head -1)}"
echo "APK=${APK:-none}"
OUT="${OUT:-$ROOT/ci-results/screens}"
mkdir -p "$OUT"

shot() {
  adb exec-out screencap -p > "$OUT/$1.png" 2>/dev/null
  bytes=$(stat -c%s "$OUT/$1.png" 2>/dev/null || echo 0)
  echo "SHOT $1 bytes=$bytes"
}

dump_ui() {
  adb shell uiautomator dump /sdcard/ui.xml >/dev/null 2>&1
  adb pull /sdcard/ui.xml /tmp/ui.xml >/dev/null 2>&1
}

# centre of the first node whose text or content description is exactly $1
find_center() {
  python3 - "$1" <<'PY'
import re, sys, xml.etree.ElementTree as ET
want = sys.argv[1]
try:
    tree = ET.parse('/tmp/ui.xml')
except Exception:
    sys.exit(0)
for n in tree.iter('node'):
    for key in ('text', 'content-desc'):
        if (n.get(key) or '').strip() == want:
            m = re.findall(r'-?\d+', n.get('bounds') or '')
            if len(m) == 4:
                print((int(m[0]) + int(m[2])) // 2, (int(m[1]) + int(m[3])) // 2)
                sys.exit(0)
PY
}

tap_text() {
  dump_ui
  read -r x y <<< "$(find_center "$1")"
  if [ -z "${x:-}" ]; then
    echo "NOTFOUND \"$1\""
    return 1
  fi
  echo "TAP \"$1\" at $x $y"
  adb shell input tap "$x" "$y"
  sleep 3
  return 0
}

echo "== install"
adb install -r "$APK" || { echo "INSTALL FAILED"; exit 1; }
adb shell settings put global window_animation_scale 0 || true
adb shell settings put global transition_animation_scale 0 || true
adb shell settings put global animator_duration_scale 0 || true

echo "== launch"
adb shell am start -W -n "$PKG/.MainActivity" || { echo "LAUNCH FAILED"; exit 1; }
sleep 12
adb shell dumpsys window | grep -m1 mCurrentFocus || true
shot 00_main

# a first-run dialog or an update prompt may be sitting over the main screen
if tap_text "إغلاق"; then
  echo "dismissed a dialog"
  shot 00b_after_dialog
fi

echo "== options menu"
if ! tap_text "قائمة الخيارات"; then
  shot 00c_menu_not_found
  adb shell uiautomator dump /sdcard/ui.xml >/dev/null 2>&1
  adb pull /sdcard/ui.xml /tmp/ui.xml >/dev/null 2>&1
  echo "UI DUMP of the main screen:"
  python3 - <<'PY'
import xml.etree.ElementTree as ET
try:
    tree = ET.parse('/tmp/ui.xml')
except Exception as e:
    print("no dump:", e); raise SystemExit
for n in tree.iter('node'):
    t = (n.get('text') or '').strip()
    d = (n.get('content-desc') or '').strip()
    if t or d:
        print(repr(t), repr(d), n.get('bounds'))
PY
  exit 1
fi
shot 01_options_menu

for entry in "التواصل مع المطور:02_contact" "الإعدادات:03_settings" "الإشعارات:04_notices" "إرسال اقتراح:05_suggest" "حول:06_about"; do
  label="${entry%%:*}"
  slug="${entry##*:}"
  echo "== screen $slug ($label)"
  if tap_text "$label"; then
    shot "$slug"
    adb shell input keyevent 4
    sleep 3
    shot "${slug}_back"
  else
    shot "${slug}_not_found"
  fi
done

shot 07_final
echo "== done"
ls -l "$OUT"
