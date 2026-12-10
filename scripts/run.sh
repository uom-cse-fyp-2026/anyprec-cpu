#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$(pwd -P)
state=$root/.anyprec-run

die() { printf '%s\n' "$*" >&2; exit 1; }

session_alive() {
    tmux -L "${dir##*/}" has-session -t '=job' 2>/dev/null
}

step() {
    local name=$1
    shift
    printf '%s\n' "$name" > "$dir/stage.tmp"
    mv -- "$dir/stage.tmp" "$dir/stage"
    printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$name" | tee -a "$dir/output.log"
    "$@" 2>&1 | tee -a "$dir/output.log"
}

finish() {
    local code=$?
    printf '%s\n' "$code" > "$dir/exit.tmp"
    mv -- "$dir/exit.tmp" "$dir/exit"
}

case "$1" in
    worker)
        dir=$2
        task=$3
        trap finish EXIT
        export PYTHONUNBUFFERED=1
        if [[ ! -f uv.lock ]]; then
            step lock uv lock
        fi
        if [[ $task == baseline ]]; then
            for phase in build info smoke check; do step "$phase" just "$phase"; done
        else
            step "$task" just "$task"
        fi
        ;;
    start)
        task=$2
        case "$task" in
            baseline|build|download|smoke|check|test) ;;
            *) die "Choose baseline, build, download, smoke, check or test." ;;
        esac
        command -v tmux >/dev/null || die "Install tmux on the VM to start a background run."
        command -v flock >/dev/null || die "Install util-linux on the VM for flock."
        mkdir -p -- "$state"
        exec 9>"$state/launch.lock"
        flock -x 9
        if [[ -f $state/latest ]]; then
            dir=$(<"$state/latest")
            if session_alive; then
                die "A run is active. Use just status or just attach."
            fi
        fi
        runs=${ANYPREC_ARTIFACT_DIR:-artifacts}/runs
        mkdir -p -- "$runs"
        runs=$(cd -- "$runs" && pwd -P)
        dir=$(mktemp -d "$runs/anyprec-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
        printf '%s\n' "$task" > "$dir/task"
        printf 'starting\n' > "$dir/stage"
        touch "$dir/output.log"
        # Publish the pointer only after the server accepts the launch. Each new
        # server inherits this shell's current PATH, thread and storage settings.
        tmux -L "${dir##*/}" -f /dev/null new-session -d -s job -c "$root" \
            bash "$root/scripts/run.sh" worker "$dir" "$task" 9>&-
        printf '%s\n' "$dir" > "$state/latest.tmp"
        mv -- "$state/latest.tmp" "$state/latest"
        printf 'Launched %s. Use just status or just attach.\nLog: %s/output.log\n' "$task" "$dir"
        ;;
    status|attach)
        if [[ ! -f $state/latest ]]; then
            [[ $1 == status ]] || die "No run to attach to. Start one with just run."
            printf 'Idle. No background run recorded for this checkout.\n'
            exit 0
        fi
        dir=$(<"$state/latest")
        [[ -d $dir ]] || die "The recorded run directory is unavailable: $dir"
        command -v tmux >/dev/null || die "Install tmux on the VM to inspect sessions."
        code=0
        if [[ ! -f $dir/exit ]] && session_alive; then
            if [[ $1 == attach ]]; then
                if TMUX= tmux -L "${dir##*/}" attach-session -t '=job'; then exit 0; fi
                [[ -f $dir/exit ]] || die "Could not attach. Check just status."
            fi
            outcome=running
        else
            outcome=interrupted
            code=1
        fi
        if [[ -f $dir/exit ]]; then
            code=$(<"$dir/exit")
            if [[ $code == 0 ]]; then outcome=succeeded; else outcome="failed (exit $code)"; fi
        fi
        printf 'Job: %s\nStage: %s\nStatus: %s\nLog: %s/output.log\n' \
            "$(<"$dir/task")" "$(<"$dir/stage")" "$outcome" "$dir"
        tail -n 8 -- "$dir/output.log"
        exit "$code"
        ;;
    *) die "Unknown run control: $1" ;;
esac
