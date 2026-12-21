#!/usr/bin/env bash
# Cuts the emulator off the network, and pins the developer's bot domain to 127.0.0.1, so an app run
# in CI can never register a device with the real bot. Runs before the app is installed or started.
#
# Two layers on purpose: airplane mode stops everything, and the hosts entry keeps the bot
# unreachable even if the network comes back by accident.
set -uo pipefail

DOMAIN="${BOT_DOMAIN:-alfareed-bot.alklafmhmdaymn.workers.dev}"

echo "== cutting the network"
adb shell cmd connectivity airplane-mode enable 2>&1 || true
adb shell svc wifi disable 2>&1 || true
adb shell svc data disable 2>&1 || true
sleep 2
echo "airplane_mode=$(adb shell settings get global airplane_mode_on 2>/dev/null | tr -d '\r')"
echo "wifi=$(adb shell settings get global wifi_on 2>/dev/null | tr -d '\r')"

echo "== hosts override for $DOMAIN"
adb root >/dev/null 2>&1 || true
sleep 2
adb remount >/dev/null 2>&1 || true
adb shell "mount -o rw,remount / 2>/dev/null; mount -o rw,remount /system 2>/dev/null; mount -o rw,remount /etc 2>/dev/null; true" >/dev/null 2>&1 || true
adb shell "grep -q '$DOMAIN' /etc/hosts 2>/dev/null || echo '127.0.0.1 $DOMAIN' >> /etc/hosts" 2>&1 || true
echo "-- /etc/hosts now:"
adb shell "cat /etc/hosts" 2>&1 | tail -6
if adb shell "grep -q '$DOMAIN' /etc/hosts" >/dev/null 2>&1; then
  echo "HOSTS OVERRIDE OK"
else
  echo "HOSTS OVERRIDE FAILED - the system image would not take the line"
fi

echo "== blocking every https connection at the firewall as the second layer"
adb shell "iptables -C OUTPUT -p tcp --dport 443 -j REJECT 2>/dev/null || iptables -A OUTPUT -p tcp --dport 443 -j REJECT" 2>&1 || true
adb shell "iptables -C OUTPUT -p tcp --dport 443 -j REJECT" >/dev/null 2>&1 && echo "HTTPS BLOCK OK" || echo "HTTPS BLOCK FAILED"

echo "== reachability check"
if adb shell "ping -c 1 -W 3 $DOMAIN" >/dev/null 2>&1; then
  echo "OFFLINE FAILED: $DOMAIN answered a ping"
else
  echo "OFFLINE: ping to $DOMAIN failed"
fi
if adb shell "ping -c 1 -W 3 1.1.1.1" >/dev/null 2>&1; then
  echo "OFFLINE FAILED: the internet answered a ping"
else
  echo "OFFLINE: ping to 1.1.1.1 failed"
fi

echo "== what the app says about the bot (empty before it runs)"
adb shell "run-as com.alfareed.app cat files/log/alfareed.log 2>/dev/null | grep -a 'بوت' | tail -5" 2>&1 || true
