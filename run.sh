#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH="$SCRIPT_DIR/third_party/sherpa-onnx/lib:${LD_LIBRARY_PATH:-}"

exec "$SCRIPT_DIR/bin/my_asr_test" "$@"
