#!/usr/bin/env bash
# Run the instrumented tests and sample the app's memory while they run.
#
# The tracks model needs a lot of RAM, so the emulator runs with 6 GB and this records the
# highest PSS/RSS the app reaches: that number is what decides whether a real 3 GB or 4 GB
# phone can run the tool.
set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bash "$here/offline.sh"

out="${RSS_OUT:-../ci-results/rss.txt}"
mkdir -p "$(dirname "$out")"
: > "$out"
echo "started $(date -u +%H:%M:%S)" >> "$out"

# A per-test cap: a test that hangs would otherwise hold the whole job until its 90 minute timeout.
./gradlew --no-daemon -PalfareedX86 connectedDebugAndroidTest --info \
  -Pandroid.testInstrumentationRunnerArguments.timeout_msec="${TEST_TIMEOUT_MS:-300000}" &
gradle_pid=$!

max_pss=0
max_rss=0
samples=0
while kill -0 "$gradle_pid" 2>/dev/null; do
  mem=$(adb shell dumpsys meminfo com.alfareed.app 2>/dev/null | tr -d '\r')
  pss=$(echo "$mem" | grep -m1 -E "TOTAL PSS:" | grep -oE "[0-9]+" | head -1)
  rss=$(echo "$mem" | grep -m1 -E "TOTAL RSS:" | grep -oE "[0-9]+" | head -1)
  if [ -n "${pss:-}" ]; then
    samples=$((samples+1))
    [ "$pss" -gt "$max_pss" ] && max_pss=$pss
    [ "${rss:-0}" -gt "$max_rss" ] && max_rss=${rss:-0}
    echo "$(date -u +%H:%M:%S) pss_kb=$pss rss_kb=${rss:-0}" >> "$out"
  fi
  sleep 2
done

wait "$gradle_pid"
status=$?

# The bundle's own screenshot test writes its findings to logcat, which Gradle does not print.
adb logcat -d 2>/dev/null | grep -a 'MENUSHOT' > "${MENUSHOT_OUT:-../ci-results/menushot.txt}" || true
echo "MENUSHOT lines captured: $(wc -l < "${MENUSHOT_OUT:-../ci-results/menushot.txt}" 2>/dev/null || echo 0)"

# The tests launch the app too, so the same question applies: did it reach the bot?
adb shell "run-as com.alfareed.app cat files/log/alfareed.log 2>/dev/null | grep -a 'بوت' | tail -8" 2>&1 || true
adb shell pm clear com.alfareed.app 2>&1 || true
echo "samples=$samples max_pss_kb=$max_pss max_rss_kb=$max_rss" >> "$out"
echo "RSS samples=$samples max_pss_kb=$max_pss max_rss_kb=$max_rss"
exit "$status"
