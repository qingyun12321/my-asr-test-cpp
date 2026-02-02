#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TARGET_DIR=${1:-/data/local/tmp/my-asr-test-cpp}
RUN_FLAG=${2:-}

WIN_HDC_PATH="C:\\Program Files\\command-line-tools\\sdk\\default\\openharmony\\toolchains\\hdc.exe"
HDC_BIN="${HDC_BIN:-}"
HDC_IS_WINDOWS=0

if [ -z "$HDC_BIN" ]; then
  if command -v wslpath >/dev/null 2>&1; then
    HDC_BIN=$(wslpath "$WIN_HDC_PATH")
  fi
fi

if [ -z "$HDC_BIN" ] || [ ! -x "$HDC_BIN" ]; then
  if command -v hdc >/dev/null 2>&1; then
    HDC_BIN=$(command -v hdc)
  fi
fi

if [ -z "$HDC_BIN" ] || [ ! -x "$HDC_BIN" ]; then
  echo "hdc not found. Set HDC_BIN or ensure hdc is in PATH." >&2
  echo "Tried Windows path: $WIN_HDC_PATH" >&2
  exit 1
fi

case "$HDC_BIN" in
  *.exe) HDC_IS_WINDOWS=1 ;;
esac

TMP_DIR=$(mktemp -d)
ARCHIVE="$TMP_DIR/my-asr-test-cpp.tar.gz"
REMOTE_ARCHIVE="/data/local/tmp/my-asr-test-cpp.tar.gz"

cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

# If using Windows hdc.exe under WSL, put the archive on a Windows-mounted path.
if [ "$HDC_IS_WINDOWS" -eq 1 ]; then
  if [ -d "/mnt/c/Windows/Temp" ] && [ -w "/mnt/c/Windows/Temp" ]; then
    TMP_DIR=$(mktemp -d -p /mnt/c/Windows/Temp my-asr-test-cpp.XXXXXX)
  elif [ -d "/mnt/c/Users/Public" ] && [ -w "/mnt/c/Users/Public" ]; then
    TMP_DIR=$(mktemp -d -p /mnt/c/Users/Public my-asr-test-cpp.XXXXXX)
  else
    echo "Windows temp directory not writable; falling back to /tmp." >&2
    TMP_DIR=$(mktemp -d)
  fi
  ARCHIVE="$TMP_DIR/my-asr-test-cpp.tar.gz"
fi

# Package current project (excluding build cache to reduce size)
tar -czf "$ARCHIVE" \
  --exclude "./build-ohos-arm64-v8a" \
  -C "$SCRIPT_DIR" .

echo "Sending archive to device..."
LOCAL_ARCHIVE="$ARCHIVE"
if [ "$HDC_IS_WINDOWS" -eq 1 ] && command -v wslpath >/dev/null 2>&1; then
  LOCAL_ARCHIVE=$(wslpath -w "$ARCHIVE")
fi
"$HDC_BIN" file send "$LOCAL_ARCHIVE" "$REMOTE_ARCHIVE"

echo "Extracting on device..."
"$HDC_BIN" shell "rm -rf '$TARGET_DIR' && mkdir -p '$TARGET_DIR' && tar -xzf '$REMOTE_ARCHIVE' -C '$TARGET_DIR' && chmod +x '$TARGET_DIR/run.sh' '$TARGET_DIR/bin/my_asr_test'"

if [ "$RUN_FLAG" = "--run" ]; then
  echo "Running on device..."
  "$HDC_BIN" shell "cd '$TARGET_DIR' && ./run.sh"
else
  echo "Deployed to $TARGET_DIR"
  echo "Run: $HDC_BIN shell \"cd '$TARGET_DIR' && ./run.sh\""
fi
