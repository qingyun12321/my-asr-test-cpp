#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="$SCRIPT_DIR/build-ohos-arm64-v8a"

if [ -z "${OHOS_SDK_NATIVE_DIR:-}" ]; then
  # Fallback to sibling command-line-tools (same parent directory).
  if [ -d "$SCRIPT_DIR/../command-line-tools/sdk/default/openharmony/native" ]; then
    OHOS_SDK_NATIVE_DIR="$SCRIPT_DIR/../command-line-tools/sdk/default/openharmony/native"
  fi
fi

if [ -z "${OHOS_SDK_NATIVE_DIR:-}" ] || [ ! -d "$OHOS_SDK_NATIVE_DIR" ]; then
  echo "Please set OHOS_SDK_NATIVE_DIR to your OpenHarmony native SDK path." >&2
  exit 1
fi

export PATH="$OHOS_SDK_NATIVE_DIR/build-tools/cmake/bin:$OHOS_SDK_NATIVE_DIR/llvm/bin:$PATH"
OHOS_TOOLCHAIN_FILE="$OHOS_SDK_NATIVE_DIR/build/cmake/ohos.toolchain.cmake"

if [ ! -f "$OHOS_TOOLCHAIN_FILE" ]; then
  echo "Toolchain not found: $OHOS_TOOLCHAIN_FILE" >&2
  exit 1
fi

echo "Using OHOS SDK: $OHOS_SDK_NATIVE_DIR"

cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" \
  -DCMAKE_TOOLCHAIN_FILE="$OHOS_TOOLCHAIN_FILE" \
  -DOHOS_ARCH=arm64-v8a \
  -DCMAKE_BUILD_TYPE=Release

cmake --build "$BUILD_DIR" -j"$(nproc)"

echo "\nBuilt: $SCRIPT_DIR/bin/my_asr_test"
