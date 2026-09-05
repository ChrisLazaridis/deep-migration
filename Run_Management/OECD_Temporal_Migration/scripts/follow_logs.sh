#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../env.sh"

selector="${1:-all}"
shopt -s nullglob
files=()
case "$selector" in
    hpo) files=("$LOG_ROOT/hpo.log" "$LOG_ROOT/hpo"/*.log) ;;
    tower_a|tower_b|tower_c) files=("$LOG_ROOT/hpo/${selector}.log") ;;
    training) files=("$LOG_ROOT/training.log" "$LOG_ROOT/training"/*.log) ;;
    evaluation) files=("$LOG_ROOT/evaluation.log" "$LOG_ROOT/evaluation"/*.log) ;;
    all) mapfile -d '' files < <(find "$LOG_ROOT" -type f -name '*.log' -print0 | sort -z) ;;
    *) echo "usage: $0 {hpo|tower_a|tower_b|tower_c|training|evaluation|all}" >&2; exit 2 ;;
esac
shopt -u nullglob

existing=()
for file in "${files[@]}"; do
    [[ -f "$file" ]] && existing+=("$file")
done
if [[ "${#existing[@]}" == 0 ]]; then
    echo "no matching logs yet: $selector" >&2
    exit 1
fi
exec tail -F "${existing[@]}"

