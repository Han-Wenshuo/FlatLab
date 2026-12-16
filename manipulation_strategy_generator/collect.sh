#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
case "${1:-}" in
  rigid|deformable) mode=$1; shift ;;
  *) echo "Usage: collect.sh rigid|deformable CATEGORY INDEX [options]" >&2; exit 2 ;;
esac
exec "${ISAACSIM_ROOT:?}/python.sh" "manipulation_strategy_generator/data_collection/$mode.py" "$@"
