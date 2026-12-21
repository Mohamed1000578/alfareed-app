#!/usr/bin/env bash
# Settings probe: photograph the settings screen, switch the language, and exercise the save folder.
#
# Runs inside the emulator action. Every step writes a picture plus a .txt holding the focused
# window, the process id and every text on the glass, so a step that does not do what it should is
# reported with what was actually there. Labels are looked up from a list of candidates in both
# languages; nothing is tapped blind, and a missing control is reported instead of guessed.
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

OUT="${OUT:-$ROOT/ci-results/settings}"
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

record() {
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
    echo "CHECKED:"
    python3 - <<'PY'
import xml.etree.ElementTree as ET
try:
    tree = ET.parse('/tmp/ui.xml')
except Exception:
    raise SystemExit(0)
for n in tree.iter('node'):
    t = (n.get('text') or '').strip()
    if n.get('checkable') == 'true':
        print('  CHECKABLE "%s" checked=%s' % (t, n.get('checked')))
PY
    echo "FATAL:"
    adb logcat -d -b crash -t 40 2>/dev/null | grep -aA20 'FATAL EXCEPTION' | head -25
  } > "$OUT/$1.txt"
  sed 's/^/  /' "$OUT/$1.txt" | head -8
}

find_center() { # $@ = candidate labels
  python3 - "$@" <<'PY'
import re, sys, xml.etree.ElementTree as ET
wants = sys.argv[1:]
try:
    tree = ET.parse('/tmp/ui.xml')
except Exception:
    sys.exit(0)
for n in tree.iter('node'):
    for key in ('text', 'content-desc'):
        v = (n.get(key) or '').strip()
        if v in wants:
            m = re.findall(r'-?\d+', n.get('bounds') or '')
            if len(m) == 4:
                print((int(m[0]) + int(m[2])) // 2, (int(m[1]) + int(m[3])) // 2, v)
                sys.exit(0)
PY
}

tap_any() { # $@ = candidate labels
  dump_ui
  read -r x y hit <<< "$(find_center "$@")"
  if [ -z "${x:-}" ]; then
    echo "  NOTFOUND: $*"
    return 1
  fi
  echo "  TAP \"$hit\" at $x $y"
  adb shell input tap "$x" "$y"
  sleep 3
  return 0
}

alive() { [ -n "$(adb shell pidof $PKG 2>/dev/null)" ]; }

start_app() {
  adb shell am force-stop $PKG >/dev/null 2>&1
  sleep 1
  adb shell am start -W -n "$PKG/.MainActivity" >/dev/null 2>&1
  sleep 8
  alive
}

scroll_down() { adb shell input swipe 540 1900 540 700 350; sleep 2; }
scroll_top() { adb shell input swipe 540 700 540 1900 200; adb shell input swipe 540 700 540 1900 200; adb shell input swipe 540 700 540 1900 200; sleep 2; }

open_settings() {
  tap_any "قائمة الخيارات" "Options menu" "Options" || return 1
  tap_any "الإعدادات" "Settings" || return 1
  sleep 2
  return 0
}

echo "== install"
adb install -r "$APK" || { echo "INSTALL FAILED"; exit 1; }
adb shell settings put global window_animation_scale 0 || true
adb shell settings put global transition_animation_scale 0 || true
adb shell settings put global animator_duration_scale 0 || true

echo "== version"
adb shell dumpsys package $PKG | grep -m2 versionName || true

echo "== phase A: settings in Arabic, top to bottom"
start_app || echo "  APP NOT RUNNING AFTER START"
open_settings || { shot A0_no_settings; record A0_no_settings; }
for i in 1 2 3 4; do
  shot "A${i}_settings_ar"
  record "A${i}_settings_ar"
  scroll_down
done

echo "== phase B: switch the language"
start_app || true
open_settings || { shot B0_no_settings; record B0_no_settings; }
scroll_top
shot B1_settings_top
record B1_settings_top
if tap_any "اللغة" "Language"; then
  shot B2_language_dialog
  record B2_language_dialog
  if tap_any "English" "الإنجليزية" "English (United States)"; then
    shot B3_after_choosing_english
    record B3_after_choosing_english
    tap_any "تعيد التشغيل الآن" "إعادة التشغيل" "Restart now" "Restart" "حفظ" "Save" || echo "  NO RESTART BUTTON FOUND"
    sleep 4
    shot B4_after_restart_tap
    record B4_after_restart_tap
  else
    echo "  ENGLISH NOT IN THE LANGUAGE LIST"
  fi
fi

echo "== phase B2: settings in English"
sleep 3
start_app || echo "  APP NOT RUNNING AFTER START"
open_settings || { shot C0_no_settings; record C0_no_settings; }
for i in 1 2 3 4; do
  shot "C${i}_settings_en"
  record "C${i}_settings_en"
  scroll_down
done

echo "== phase D: save folder"
start_app || true
open_settings || true
scroll_top
if tap_any "اختر مجلد الحفظ" "Choose save folder" "Save folder"; then
  sleep 3
  shot D1_folder_picker
  record D1_folder_picker
  tap_any "Downloads" "التنزيلات" "Download" || echo "  DOWNLOADS NOT IN THE PICKER"
  sleep 2
  shot D2_picker_downloads
  record D2_picker_downloads
  tap_any "USE THIS FOLDER" "استخدام هذا المجلد" "Use this folder" || echo "  NO USE-THIS-FOLDER BUTTON"
  sleep 2
  shot D3_permission_dialog
  record D3_permission_dialog
  tap_any "ALLOW" "السماح" "Allow" || echo "  NO ALLOW BUTTON"
  sleep 3
  shot D4_back_in_app
  record D4_back_in_app
  tap_any "حفظ الإعدادات" "Save settings" "Save" || echo "  NO SAVE BUTTON"
  sleep 2
  shot D5_after_save
  record D5_after_save
else
  echo "  NO SAVE-FOLDER CONTROL IN THIS BUILD"
  shot D0_no_folder_control
  record D0_no_folder_control
fi

echo "== stored preferences"
adb shell run-as $PKG sh -c 'ls -l shared_prefs 2>/dev/null; for f in shared_prefs/*.xml; do echo "--- $f"; cat "$f"; done' > "$OUT/prefs.txt" 2>&1 || echo "run-as failed" >> "$OUT/prefs.txt"
sed 's/^/  /' "$OUT/prefs.txt" | head -40

echo "== done"
ls -l "$OUT"
