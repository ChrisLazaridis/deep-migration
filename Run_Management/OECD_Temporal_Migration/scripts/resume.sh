#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
action="${1:-}"
shift || true
case "$action" in
    hpo) exec "$SCRIPT_ROOT/run_hpo.sh" resume "$@" ;;
    training) exec "$SCRIPT_ROOT/run_training.sh" resume ;;
    evaluation) exec "$SCRIPT_ROOT/run_evaluation.sh" resume ;;
    *) echo "usage: $0 {hpo|training|evaluation} [HPO options]" >&2; exit 2 ;;
esac

