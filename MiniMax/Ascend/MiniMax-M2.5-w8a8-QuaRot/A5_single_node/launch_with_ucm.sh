#!/usr/bin/env bash
set -e

: "${MODEL_PATH:?Set MODEL_PATH before running}"
: "${UCM_CONFIG_FILE:?Set UCM_CONFIG_FILE before running}"
if [ ! -f "$UCM_CONFIG_FILE" ] || [ ! -r "$UCM_CONFIG_FILE" ]; then
    echo "UCM_CONFIG_FILE must point to a readable regular file: $UCM_CONFIG_FILE" >&2
    exit 1
fi

export ENABLE_UCM_PATCH=1
KV_TRANSFER_CONFIG="$(python3 -c 'import json, sys; print(json.dumps({
    "kv_connector": "UCMConnector",
    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"UCM_CONFIG_FILE": sys.argv[1]},
}))' "$UCM_CONFIG_FILE")"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/launch.sh" \
    --enable-prefix-caching \
    --kv-transfer-config "$KV_TRANSFER_CONFIG" \
    "$@"
