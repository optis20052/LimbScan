#!/usr/bin/env bash
# Replays a recorded scan session (app/lib/trace) through the CURRENT app code and prints what the app did then
# (REC) and does now (NEW), side by side. See test/replay/.
#
#   tool/replay.sh               the newest recording on the server
#   tool/replay.sh --phone       the newest recording on the phone connected by USB
#   tool/replay.sh --list        the recordings on the server
#   tool/replay.sh NAME|FILE     one recording: a name on the server (trace_2026-...jsonl.gz) or a local file
#
# Settings (environment): LIMBSCAN_TRACE_HOST (ssh host of the server), LIMBSCAN_TRACE_DIR (its traces folder),
# FLUTTER (flutter binary).
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=${LIMBSCAN_TRACE_HOST:-limbpc-ts}
REMOTE=${LIMBSCAN_TRACE_DIR:-ls2/backend/data/traces}
CACHE=build/traces
FLUTTER=${FLUTTER:-$(command -v flutter || echo "$HOME/development/flutter/bin/flutter")}
ADB=${ADB:-$(command -v adb || echo "$HOME/Android/sdk/platform-tools/adb")}
PHONE_DIR=/sdcard/Android/data/com.spentys.limbscan/files/traces
mkdir -p "$CACHE"

case "${1:-}" in
  --list) ssh "$HOST" "ls -1t $REMOTE" ; exit 0 ;;
  --phone)
    name=$("$ADB" shell "ls -1t $PHONE_DIR/*.jsonl.gz $PHONE_DIR/sent/*.jsonl.gz 2>/dev/null" | head -1 | tr -d '\r')
    [ -n "$name" ] || { echo "no recording on the phone"; exit 1; }
    "$ADB" pull "$name" "$CACHE/" >/dev/null
    file="$CACHE/$(basename "$name")" ;;
  "")
    name=$(ssh "$HOST" "ls -1t $REMOTE | head -1")
    [ -n "$name" ] || { echo "no recording on the server"; exit 1; }
    scp -q "$HOST:$REMOTE/$name" "$CACHE/"
    file="$CACHE/$name" ;;
  *)
    if [ -f "$1" ]; then file=$1; else scp -q "$HOST:$REMOTE/$1" "$CACHE/"; file="$CACHE/$1"; fi ;;
esac

file=$(realpath "$file")
echo "replaying $file"
"$FLUTTER" test test/replay/replay_test.dart --dart-define=TRACE="$file" >"$file.log" 2>&1 || { tail -40 "$file.log"; exit 1; }
cat "$file.replay.txt"
echo
echo "(app log of the replay: $file.log)"
