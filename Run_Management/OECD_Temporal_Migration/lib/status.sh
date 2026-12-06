#!/usr/bin/env bash

set -euo pipefail

STATUS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$STATUS_ROOT/jobs.sh"

show_driver() {
    local stage="$1"
    local path
    path="$(pid_file_for "$stage" driver)"
    printf 'driver: '
    if [[ ! -f "$path" ]]; then
        printf 'not-running\n'
    elif pid_record_matches_owner "$path"; then
        local pid start elapsed
        pid="$(pid_value "$path" pid)"
        start="$(pid_value "$path" start_epoch)"
        elapsed="$(( $(date +%s) - start ))"
        printf 'running pid=%s pgid=%s elapsed=%ss\n' "$pid" "$(pid_value "$path" pgid)" "$elapsed"
        printf 'children:\n'
        ps -eo pid=,ppid=,pgid=,user=,etime=,args= | awk -v pgid="$(pid_value "$path" pgid)" '$3 == pgid {print "  " $0}'
    else
        printf 'STALE pid-file=%s\n' "$path"
    fi
    printf 'latest driver state: %s\n' "$(status_value "$stage" driver state 2>/dev/null || echo none)"
}

show_jobs() {
    local stage="$1"
    local path job state code updated
    printf 'jobs:\n'
    shopt -s nullglob
    local files=("$STATE_ROOT/$stage"/*.status)
    shopt -u nullglob
    if [[ "${#files[@]}" == 0 ]]; then
        printf '  none\n'
        return 0
    fi
    for path in "${files[@]}"; do
        job="$(status_value "$stage" "$(basename "$path" .status)" job 2>/dev/null || basename "$path" .status)"
        state="$(awk -F= '$1 == "state" {print $2; exit}' "$path")"
        code="$(awk -F= '$1 == "exit_code" {print $2; exit}' "$path")"
        updated="$(awk -F= '$1 == "updated_at" {print $2; exit}' "$path")"
        printf '  %-28s state=%-10s exit=%-4s updated=%s\n' "$job" "$state" "$code" "$updated"
    done
}

show_scientific_outputs() {
    local stage="$1"
    printf 'scientific outputs (read-only):\n'
    if [[ "$EXECUTION_BACKEND" == singularity && ! -f "$IMAGE" && ! -d "$IMAGE" ]]; then
        printf '  container unavailable: %s\n' "${IMAGE:-<unset>}"
        return 0
    fi
    managed_python status "report_$stage" cpu \
        "$OPS_ROOT/lib/status_report.py" --output-root "$OUTPUT_ROOT" ||
        printf '  status report unavailable\n'
}

show_gpu() {
    printf 'GPU physical=%s (logical cuda:0 in masked jobs):\n' "$PHYSICAL_GPU"
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        printf '  nvidia-smi unavailable\n'
        return 0
    fi
    if [[ "$DGX_GPU_POLICY" == "1" ]]; then
        nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,memory.total \
            --format=csv,noheader,nounits 2>/dev/null |
            awk -F, -v wanted="$DGX_GPU_UUID" \
                '{gsub(/ /, "", $2)} $2 == wanted {print "  gpu=" $0}' || true
    else
        nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,memory.total \
            --format=csv,noheader,nounits 2>/dev/null |
            awk -F, -v wanted="$PHYSICAL_GPU" '$1 + 0 == wanted {print "  gpu=" $0}' || true
    fi
    while IFS=',' read -r uuid pid process memory; do
        pid="${pid// /}"
        [[ -n "$pid" ]] || continue
        if [[ "$DGX_GPU_POLICY" == "1" && "$uuid" != "$DGX_GPU_UUID" ]]; then
            continue
        fi
        command_line="$(ps -o args= -p "$pid" 2>/dev/null || true)"
        if [[ "$command_line" == *"$PROJECT_ROOT"* || "$command_line" == *"$OPS_ROOT"* ]]; then
            printf '  relevant_process=gpu_uuid=%s pid=%s command=%s memory=%s\n' "$uuid" "$pid" "$command_line" "$memory"
        else
            printf '  other_process=gpu_uuid=%s pid=%s command=%s memory=%s\n' "$uuid" "$pid" "$command_line" "$memory"
        fi
    done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory \
        --format=csv,noheader,nounits 2>/dev/null || true)
}

show_stage() {
    local stage="$1"
    printf '\n=== %s ===\n' "$stage"
    show_driver "$stage"
    show_jobs "$stage"
    show_scientific_outputs "$stage"
    show_gpu
}
