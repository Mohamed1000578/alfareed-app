#!/usr/bin/env bash
# Open the app, open «قائمة الخيارات», and photograph the menu and every screen in it.
#
# Runs inside the emulator action, so the device is alive. Each picture goes to ci-results/screens
# under a name that says which screen it is. After every item the script records the focused window
# and the visible node texts, so a screen that does not open is reported with what was actually on
# the glass instead of a guess. A missing control stops that item only; the rest still run.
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

# print every non-empty text / content-desc on the current screen
texts() {
  dump_ui
  python3 - <<'PY'
import xml.etree.ElementTree as ET
try:
    tree = ET.parse('/tmp/ui.xml')
except Exception:
    print('  (no ui dump)')
    raise SystemExit(0)
seen = []
for n in tree.iter('node'):
    for key in ('text', 'content-desc'):
        v = (n.get(key) or '').strip()
        if v and v not in seen:
            seen.append(v)
print('  TEXTS: ' + ' | '.join(seen))
PY
}

focus() {
  echo "  FOCUS: $(adb shell dumpsys window 2>/dev/null | grep -m1 mCurrentFocus | tr -s ' ')"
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
    echo "  NOTFOUND \"$1\""
    return 1
  fi
  echo "  TAP \"$1\" at $x $y"
  adb shell input tap "$x" "$y"
  sleep 3
  return 0
}

on_main() {
  dump_ui
  grep -q 'اختر ملف' /tmp/ui.xml 2>/dev/null
}

back_to_main() {
  local i
  for i in 1 2 3 4; do
    if on_main; then return 0; fi
    echo "  BACK (press $i)"
    adb shell input keyevent 4
    sleep 2
  done
  on_main
}

echo "== install"
adb install -r "$APK" || { echo "INSTALL FAILED"; exit 1; }
adb shell settings put global window_animation_scale 0 || true
adb shell settings put global transition_animation_scale 0 || true
adb shell settings put global animator_duration_scale 0 || true

echo "== launch"
adb shell am start -W -n "$PKG/.MainActivity" || { echo "LAUNCH FAILED"; exit 1; }
sleep 10
focus
shot 00_main
texts

echo "== options menu"
if ! tap_text "قائمة الخيارات"; then
  shot 00b_menu_button_missing
  texts
  exit 1
fi
focus
shot 01_options_menu
texts

# the five the owner asked for, then the other three the menu also carries
ITEMS=(
  "02_about|حول"
  "03_settings|الإعدادات"
  "04_notices|الإشعارات"
  "05_suggest|إرسال اقتراح"
  "06_contact|التواصل مع المطور"
  "07_guide|دليل الاستخدام"
  "08_whats_new|الجديد في آخر إصدار"
  "09_check_updates|التحقق من التحديثات"
)

first=1
for entry in "${ITEMS[@]}"; do
  name=${entry%%|*}
  label=${entry#*|}
  echo "== $name ($label)"
  if [ "$first" = "0" ]; then
    back_to_main || { echo "  COULD NOT RETURN TO THE MAIN SCREEN"; shot "${name}_stuck"; texts; }
    if ! tap_text "قائمة الخيارات"; then
      echo "  MENU DID NOT REOPEN"
      shot "${name}_menu_missing"
      texts
      continue
    fi
  fi
  first=0
  if ! tap_text "$label"; then
    shot "${name}_missing"
    texts
    continue
  fi
  focus
  shot "$name"
  texts
done

echo "== done"
ls -l "$OUT"
