#!/usr/bin/env bash
# Settings probe: photograph the settings screen, exercise cancel and save, switch the language to
# English, and prove the language survives a full close and reopen.
#
# Runs inside the emulator action. Every step writes a picture plus a .txt holding the focused
# window, the process id, the visible texts, the content descriptions and every checkable row with
# its own label, so a step that does not do what it should is reported with what was actually there.
# Clicks go to the clickable ancestor of a label, not to the label's own centre.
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
  adb shell rm -f /data/local/tmp/ui.xml >/dev/null 2>&1
  adb shell uiautomator dump /data/local/tmp/ui.xml >/dev/null 2>&1
  adb pull /data/local/tmp/ui.xml /tmp/ui.xml >/dev/null 2>&1
}

record() {
  dump_ui
  {
    echo "FOCUS: $(adb shell dumpsys window 2>/dev/null | grep -m1 mCurrentFocus | tr -s ' ')"
    echo "PID: $(adb shell pidof $PKG 2>/dev/null || echo none)"
    python3 /tmp/ui_report.py
    echo "FATAL:"
    adb logcat -d -b crash -t 40 2>/dev/null | grep -aA20 'FATAL EXCEPTION' | head -25
  } > "$OUT/$1.txt"
  sed 's/^/  /' "$OUT/$1.txt" | head -8
}

cat > /tmp/ui_report.py <<'PYEOF'
import re, xml.etree.ElementTree as ET
try:
    root = ET.parse('/tmp/ui.xml').getroot()
except Exception:
    print('TEXTS: (no ui dump)')
    raise SystemExit(0)

def cy(n):
    m = re.findall(r'-?\d+', n.get('bounds') or '')
    return (int(m[1]) + int(m[3])) // 2 if len(m) == 4 else None

def label_of(n):
    best, bestd = '', 10 ** 6
    for t in root.iter('node'):
        s = (t.get('text') or t.get('content-desc') or '').strip()
        if not s:
            continue
        d = abs((cy(t) or 0) - (cy(n) or 0))
        if d < bestd:
            best, bestd = s, d
    return best if bestd < 80 else '(no label found)'

vis, desc = [], []
for n in root.iter('node'):
    t = (n.get('text') or '').strip()
    d = (n.get('content-desc') or '').strip()
    if t and t not in vis:
        vis.append(t)
    if d and d not in desc:
        desc.append(d)
print('TEXTS: ' + ' | '.join(vis + [d for d in desc if d not in vis]))
print('VISIBLE: ' + ' | '.join(vis))
print('DESCS: ' + ' | '.join(desc))
print('CHECKED:')
for n in root.iter('node'):
    if n.get('checkable') == 'true':
        print('  ROW "%s" checked=%s' % (label_of(n), n.get('checked')))
PYEOF

cat > /tmp/ui_tap.py <<'PYEOF'
import re, sys, xml.etree.ElementTree as ET
mode = sys.argv[1]
wants = sys.argv[2:]
try:
    root = ET.parse('/tmp/ui.xml').getroot()
except Exception:
    sys.exit(0)
parent = {c: p for p in root.iter() for c in p}

def centre(n):
    m = re.findall(r'-?\d+', n.get('bounds') or '')
    if len(m) != 4:
        return None
    return (int(m[0]) + int(m[2])) // 2, (int(m[1]) + int(m[3])) // 2

for n in root.iter('node'):
    for key in ('text', 'content-desc'):
        v = (n.get(key) or '').strip()
        hit = (v in wants) if mode == 'exact' else any(w in v for w in wants)
        if hit:
            target = n
            p = parent.get(n)
            while p is not None:
                if p.get('clickable') == 'true':
                    target = p
                    break
                p = parent.get(p)
            c = centre(target)
            if c:
                print(c[0], c[1], v)
                sys.exit(0)
PYEOF

tap_any() {
  dump_ui
  read -r x y hit <<< "$(python3 /tmp/ui_tap.py exact "$@")"
  if [ -z "${x:-}" ]; then echo "  NOTFOUND: $*"; return 1; fi
  echo "  TAP \"$hit\" at $x $y"
  adb shell input tap "$x" "$y"
  sleep 3
  return 0
}

tap_contains() {
  dump_ui
  read -r x y hit <<< "$(python3 /tmp/ui_tap.py contains "$@")"
  if [ -z "${x:-}" ]; then echo "  NOTFOUND (contains): $*"; return 1; fi
  echo "  TAP \"$hit\" at $x $y"
  adb shell input tap "$x" "$y"
  sleep 3
  return 0
}

open_format_combo() {
  # Three ways to open the format list, because a Compose combo can hang its click on any of them.
  if tap_contains "اختر صيغة الحفظ:" "Choose the save format:"; then
    dump_ui
    if grep -q 'FLAC' /tmp/ui.xml; then echo "  COMBO OPENED BY ITS DESCRIPTION"; return 0; fi
  fi
  if tap_any "WAV" "FLAC" "MP3" "OGG"; then
    dump_ui
    if grep -q 'FLAC' /tmp/ui.xml; then echo "  COMBO OPENED BY ITS VALUE"; return 0; fi
  fi
  if tap_any "اختر صيغة الحفظ" "Choose the save format"; then
    dump_ui
    if grep -q 'FLAC' /tmp/ui.xml; then echo "  COMBO OPENED BY ITS TITLE"; return 0; fi
  fi
  echo "  COMBO DID NOT OPEN ANY OF THE THREE WAYS"
  return 1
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
scroll_top() { for i in 1 2 3; do adb shell input swipe 540 700 540 1900 200; done; sleep 2; }

open_settings() {
  # «إلغاء» may leave the options menu open, so the settings entry can already be on the glass.
  if ! tap_any "الإعدادات" "Settings"; then
    tap_any "قائمة الخيارات" "Options menu" "Options" || return 1
    tap_any "الإعدادات" "Settings" || return 1
  fi
  sleep 2
  return 0
}

on_main() { grep -q 'VISIBLE:.*اختر ملف\|VISIBLE:.*Choose a file' "$1" 2>/dev/null; }

echo "== install"
adb install -r "$APK" || { echo "INSTALL FAILED"; exit 1; }
bash "$HERE/offline.sh"
adb shell settings put global window_animation_scale 0 || true
adb shell settings put global transition_animation_scale 0 || true
adb shell settings put global animator_duration_scale 0 || true

echo "== version"
adb shell dumpsys package $PKG | grep -m2 versionName || true

echo "== phase A: settings in Arabic, top to bottom"
start_app || echo "  APP NOT RUNNING AFTER START"
echo "== did the app reach the bot?"
adb shell "run-as $PKG cat files/log/alfareed.log 2>/dev/null | grep -a 'بوت' | tail -12" > "$OUT/bot.txt" 2>&1 || true
adb shell "run-as $PKG cat files/log/alfareed.log 2>/dev/null | tail -12" > "$OUT/applog_tail.txt" 2>&1 || true
sed 's/^/  /' "$OUT/applog_tail.txt"
sed 's/^/  /' "$OUT/bot.txt"
if grep -q 'تم تخطي التسجيل' "$OUT/bot.txt"; then
  echo "  BOT REGISTRATION SKIPPED BY THE APP ITSELF"
fi
if grep -q 'بوت: تم التسجيل' "$OUT/bot.txt"; then
  echo "  BOT REGISTERED - THE DEVICE REACHED THE REAL BOT"
else
  echo "  NO REGISTRATION LINE IN THE APP LOG"
fi
if grep -q 'HTTP 200' "$OUT/bot.txt"; then echo "  BOT RETURNED 200 - ONLINE"; else echo "  NO 200 FROM THE BOT"; fi
open_settings || { shot A0_no_settings; record A0_no_settings; }
shot A1_settings_ar_top
record A1_settings_ar_top
scroll_down
shot A2_settings_ar_bottom
record A2_settings_ar_bottom
if grep -q 'VISIBLE:.*حفظ الإعدادات' "$OUT/A2_settings_ar_bottom.txt"; then echo "  SAVE BUTTON VISIBLE"; else echo "  SAVE BUTTON NOT VISIBLE"; fi
if grep -q 'VISIBLE:.*إلغاء' "$OUT/A2_settings_ar_bottom.txt"; then echo "  CANCEL BUTTON VISIBLE"; else echo "  CANCEL BUTTON NOT VISIBLE"; fi

echo "== phase E: change the format, press cancel, check nothing was kept"
start_app || true
open_settings || true
scroll_top
if open_format_combo; then
  shot E1_format_list
  record E1_format_list
  tap_contains "FLAC" || echo "  NO FLAC ITEM"
  shot E2_format_changed
  record E2_format_changed
  if grep -q 'VISIBLE:.*FLAC' "$OUT/E2_format_changed.txt"; then
    echo "  FORMAT IS NOW FLAC"
  else
    echo "  FORMAT DID NOT CHANGE - the dropdown never opened"
  fi
else
  echo "  FORMAT COMBO NOT FOUND"
fi
scroll_down
if tap_any "إلغاء" "Cancel"; then
  sleep 2
  shot E3_after_cancel
  record E3_after_cancel
  if on_main "$OUT/E3_after_cancel.txt"; then echo "  CANCEL RETURNED TO THE MAIN SCREEN"; else echo "  CANCEL DID NOT RETURN TO THE MAIN SCREEN"; fi
  if grep -q 'اتلغت التغييرات' "$OUT/E3_after_cancel.txt"; then echo "  CANCEL MESSAGE SHOWN"; else echo "  CANCEL MESSAGE NOT SHOWN"; fi
else
  echo "  NO CANCEL BUTTON"
fi
if open_settings; then
  scroll_top
  shot E4_reopened_after_cancel
  record E4_reopened_after_cancel
  if ! grep -q 'VISIBLE:.*اختر صيغة الحفظ' "$OUT/E4_reopened_after_cancel.txt"; then
    echo "  SETTINGS DID NOT REOPEN - the cancel result is unproven"
  elif grep -q 'VISIBLE:.*FLAC' "$OUT/E4_reopened_after_cancel.txt"; then
    echo "  CANCEL KEPT THE CHANGE (FLAC still selected)"
  else
    echo "  CANCEL DISCARDED THE CHANGE (WAV still selected)"
  fi
else
  echo "  SETTINGS DID NOT REOPEN AFTER CANCEL"
fi

echo "== phase G: change the format, press save, check it was kept"
start_app || true
open_settings || true
scroll_top
if open_format_combo; then
  tap_contains "FLAC" || echo "  NO FLAC ITEM"
  shot G0_format_changed
  record G0_format_changed
  if grep -q 'VISIBLE:.*FLAC' "$OUT/G0_format_changed.txt"; then
    echo "  FORMAT IS NOW FLAC BEFORE SAVING"
  else
    echo "  FORMAT DID NOT CHANGE BEFORE SAVING - the save result is unproven"
  fi
fi
scroll_down
if tap_any "حفظ الإعدادات" "Save the settings" "Save settings"; then
  sleep 2
  shot G1_after_save
  record G1_after_save
  if on_main "$OUT/G1_after_save.txt"; then echo "  SAVE RETURNED TO THE MAIN SCREEN"; else echo "  SAVE DID NOT RETURN TO THE MAIN SCREEN"; fi
  if grep -q 'حُفظت الإعدادات' "$OUT/G1_after_save.txt"; then echo "  SAVE MESSAGE SHOWN"; else echo "  SAVE MESSAGE NOT SHOWN"; fi
else
  echo "  NO SAVE BUTTON"
fi
if open_settings; then
  scroll_top
  shot G2_reopened_after_save
  record G2_reopened_after_save
  if grep -q 'VISIBLE:.*FLAC' "$OUT/G2_reopened_after_save.txt"; then
    echo "  SAVE KEPT THE CHANGE (FLAC still selected)"
  else
    echo "  SAVE DID NOT KEEP THE CHANGE"
  fi
else
  echo "  SETTINGS DID NOT REOPEN AFTER SAVE"
fi

echo "== phase B: switch the language to English"
start_app || true
open_settings || true
scroll_top
if tap_contains "اللغة: العربية" "اللغة: English" "Language: English" "Language: العربية"; then
  shot B1_language_list
  record B1_language_list
  if tap_any "English"; then
    shot B2_restart_dialog
    record B2_restart_dialog
    if tap_any "إعادة التشغيل" "Restart"; then echo "  restarted from the dialog"; else echo "  NO RESTART BUTTON FOUND"; fi
    sleep 6
    shot B3_after_restart
    record B3_after_restart
    if grep -q 'VISIBLE:.*Settings\|VISIBLE:.*اختر ملف\|VISIBLE:.*Choose a file' "$OUT/B3_after_restart.txt"; then
      echo "  THE APP CAME BACK"
    else
      echo "  THE APP DID NOT COME BACK"
    fi
  else
    echo "  ENGLISH NOT IN THE LANGUAGE LIST"
  fi
else
  echo "  LANGUAGE ROW NOT FOUND"
  shot B0_no_language_row
  record B0_no_language_row
fi

echo "== phase C: settings in English"
sleep 3
start_app || echo "  APP NOT RUNNING AFTER START"
open_settings || { shot C0_no_settings; record C0_no_settings; }
shot C1_settings_en_top
record C1_settings_en_top
scroll_down
shot C2_settings_en_bottom
record C2_settings_en_bottom
if grep -q 'VISIBLE:.*Settings' "$OUT/C1_settings_en_top.txt"; then echo "  TITLE IS Settings"; else echo "  TITLE IS NOT Settings"; fi
if grep -q 'VISIBLE:.*سرعة الصوت' "$OUT/C1_settings_en_top.txt" "$OUT/C2_settings_en_bottom.txt"; then echo "  ARABIC SPEED LINE STILL VISIBLE"; else echo "  NO ARABIC SPEED LINE UNDER THE SLIDER"; fi
if grep -q 'VISIBLE:.*بدون ضغط' "$OUT/C1_settings_en_top.txt" "$OUT/C2_settings_en_bottom.txt"; then echo "  FORMAT VALUE STILL ARABIC"; else echo "  FORMAT VALUE IS A PLAIN NAME"; fi
if grep -q 'VISIBLE:.*Run in the background' "$OUT/C1_settings_en_top.txt" "$OUT/C2_settings_en_bottom.txt"; then echo "  BACKGROUND ROW IN ENGLISH"; else echo "  BACKGROUND ROW NOT IN ENGLISH"; fi
scroll_top

echo "== phase F: does English survive a full close and reopen"
adb shell am force-stop $PKG >/dev/null 2>&1
sleep 2
adb shell am start -W -n "$PKG/.MainActivity" >/dev/null 2>&1
sleep 9
shot F1_after_force_stop
record F1_after_force_stop
if open_settings; then
  shot F2_settings_after_force_stop
  record F2_settings_after_force_stop
  if grep -q 'VISIBLE:.*Settings' "$OUT/F2_settings_after_force_stop.txt"; then
    echo "  ENGLISH SURVIVED THE RESTART"
  else
    echo "  ENGLISH WAS LOST AFTER THE RESTART"
  fi
else
  echo "  SETTINGS DID NOT OPEN AFTER THE RESTART"
  shot F2_settings_after_force_stop
  record F2_settings_after_force_stop
fi

echo "== stored preferences"
{
  echo "-- files"
  adb shell run-as $PKG ls -l shared_prefs 2>&1
  for f in $(adb shell run-as $PKG ls shared_prefs 2>/dev/null | tr -d '\r'); do
    echo "--- $f"
    adb shell run-as $PKG cat "shared_prefs/$f" 2>&1
  done
} > "$OUT/prefs.txt" 2>&1
sed 's/^/  /' "$OUT/prefs.txt" | head -40

echo "== clearing the app data so the install id is never reused"
adb shell pm clear $PKG 2>&1 || true

echo "== done"
ls -l "$OUT"
