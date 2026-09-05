#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_ROOT/../lib/status.sh"

case "${1:-all}" in
    hpo|training|evaluation)
        show_stage "$1"
        ;;
    all)
        show_stage hpo
        show_stage training
        show_stage evaluation
        ;;
    *)
        echo "usage: $0 [hpo|training|evaluation|all]" >&2
        exit 2
        ;;
esac

