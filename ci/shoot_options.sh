#!/usr/bin/env bash
# Open the app, open «قائمة الخيارات», and photograph the menu and every screen in it.
#
# Runs inside the emulator action, so the device is alive. Each picture goes to ci-results/screens
# under a name that says which screen it is, with a .txt beside it holding the focused window, the
# visible node texts and any crash the app logged at that moment. The app is restarted between items,
# so a crash on one item does not hide the others. A missing control is reported, never guessed.
set -uo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(dirname "$HERE")
cd "$ROOT/project" 2>/dev/null || cd "$ROOT"
echo "PWD=$(pwd)"

PKG=com.alfareed.app
APK=$(find . -path '*outputs/apk/debug/*' -name '*x86_64*debug.apk' | head -1)
[ -n "$APK" ] || APK=$(find . -path '*outputs/apk/debug/*' -name '*.apk' ! -name '*androidTest*' | head -1)
echo "APK=${APK:-none}"
[ -n "$APK" ] || { echo "NO APK BUILT"; exit 1; }

OUT="${OUT:-$ROOT/ci-results/screens}"
rm -rf "$OUT"; mkdir -p "$OUT"
echo "OUT=$OUT"

shot() {
  adb exec-out screencap -p > "$OUT/$1.png" 2>/dev/null
  echo "SHOT $1 bytes=$(stat -c%s "$OUT/$1.png" 2>/dev/null || echo 0)"
}

dump_ui() {
  adb shell uiautomator dump /sdcard/ui.xml >/dev/null 2>&1
  adb pull /sdcard/ui.xml /tmp/ui.xml >/dev/null 2>&1
}

record() { # $1 = name
  dump_ui
  {
    echo "FOCUS: $(adb shell dumpsys window 2>/dev/null | grep -m1 mCurrentFocus | tr -s ' ')"
    echo "PID: $(adb shell pidof $PKG 2>/dev/null || echo none)"
    python3 - <<'PY'
import xml.etree.ElementTree as ET
try:
    tree = ET.parse('/tmp/ui.xml')
except Exception:
    print('TEXTS: (no ui dump)')
    raise SystemExit(0)
seen = []
for n in tree.iter('node'):
    for key in ('text', 'content-desc'):
        v = (n.get(key) or '').strip()
        if v and v not in seen:
            seen.append(v)
print('TEXTS: ' + ' | '.join(seen))
PY
    echo "CRASH:"
    adb logcat -d -b crash -t 60 2>/dev/null | tail -20
    echo "FATAL:"
    adb logcat -d -t 400 2>/dev/null | grep -aE 'FATAL EXCEPTION|AndroidRuntime|Fatal signal' | tail -20
  } > "$OUT/$1.txt"
  adb logcat -d -b crash -t 300 > "$OUT/$1_crash.txt" 2>/dev/null
  adb logcat -d -t 300 > "$OUT/$1_logcat.txt" 2>/dev/null
  sed 's/^/  /' "$OUT/$1.txt" | head -12
}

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
    echo "  NOTFOUND \"$1\""
    return 1
  fi
  echo "  TAP \"$1\" at $x $y"
  adb shell input tap "$x" "$y"
  sleep 3
  return 0
}

alive() { [ -n "$(adb shell pidof $PKG 2>/dev/null)" ]; }

start_app() {
  adb shell am force-stop $PKG >/dev/null 2>&1
  sleep 1
  adb logcat -c >/dev/null 2>&1
  adb shell am start -W -n "$PKG/.MainActivity" >/dev/null 2>&1
  sleep 8
  alive
}

echo "== install"
adb install -r "$APK" || { echo "INSTALL FAILED"; exit 1; }
bash "$HERE/offline.sh"
adb shell settings put global window_animation_scale 0 || true
adb shell settings put global transition_animation_scale 0 || true
adb shell settings put global animator_duration_scale 0 || true

echo "== launch"
start_app || { echo "LAUNCH FAILED"; exit 1; }
shot 00_main
record 00_main

ITEMS=(
  "01_about|حول"
  "02_settings|الإعدادات"
  "03_notices|الإشعارات"
  "04_suggest|إرسال اقتراح"
  "05_contact|التواصل مع المطور"
  "06_guide|دليل الاستخدام"
  "07_whats_new|الجديد في آخر إصدار"
  "08_check_updates|التحقق من التحديثات"
)

for entry in "${ITEMS[@]}"; do
  name=${entry%%|*}
  label=${entry#*|}
  echo "== $name ($label)"
  if ! start_app; then echo "  APP NOT RUNNING AFTER START"; record "${name}_nostart"; continue; fi
  if ! tap_text "قائمة الخيارات"; then
    echo "  MENU BUTTON MISSING"
    shot "${name}_nomenu"
    record "${name}_nomenu"
    continue
  fi
  echo "  MENU OPEN: $(adb shell dumpsys window 2>/dev/null | grep -m1 mCurrentFocus | tr -s ' ')"
  if [ "$name" = "01_about" ]; then
    shot 00b_menu
    record 00b_menu
  fi
  if ! tap_text "$label"; then
    shot "${name}_missing"
    record "${name}_missing"
    continue
  fi
  shot "$name"
  record "$name"
  alive && echo "  APP STILL RUNNING" || echo "  APP DIED AFTER TAPPING \"$label\""
done

echo "== done"
ls -l "$OUT"
