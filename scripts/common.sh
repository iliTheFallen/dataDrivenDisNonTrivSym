#!/usr/bin/env bash
## @file common.sh
## @brief Shared, scheduler-neutral execution layer for the release task wrappers.
## @details
## Each visible `run_XX_*.sh` wrapper supplies only three orchestration values to
## this file: a generic task kind, a task label used for logging, and a default
## YAML configuration.  Scientific choices (equation, model, generator count,
## dataset names, integration ranges, etc.) are deliberately *not* interpreted
## here; they remain in the selected YAML file.
##
## The execution flow implemented here is:
##
##   1. `task_run()` resolves the project root/configuration and opens a unique
##      stdout/stderr capture under `log_files/`.
##   2. `task_execute()` asks `config_query.py prepare` to resolve the YAML with
##      the application's own ConfigMgr and to validate prerequisites/collisions.
##   3. If the returned plan says `skip=true` (currently the complete
##      equation-shell dataset case), the scientific application is not run.
##   4. Otherwise the module named in the plan is invoked with explicit
##      `--mainDir` and `--config` arguments.
##   5. Only after a successful application exit, `config_query.py finish`
##      verifies configured outputs and, for checkpoint-producing tasks,
##      normalizes the newly produced checkpoint directory to its canonical
##      release name.
##
## This file contains process/logging/environment orchestration only.  The
## companion `config_query.py` owns configuration-aware path and checkpoint
## validation.  Neither file changes scientific settings.
set -euo pipefail

## @brief Execute one already-resolved release task.
## @param kind Generic workflow category understood by `config_query.py`:
##             `shell`, `curves`, `discovery`, `custom`, `viz`, or `test`.
## @param config_path Absolute path to the selected YAML configuration.
## @return The scientific application's exit status, or a nonzero status from
##         prerequisite/output validation.  A configured skip returns success.
## @details
## `config_query.py prepare` returns a JSON execution plan on stdout.  Bash reads
## only the `skip` and `module` fields from that plan; the full unmodified plan
## is retained and later passed to `finish` through stdin.  This is important for
## producer tasks because the plan contains the pre-run checkpoint-directory
## snapshot used to identify exactly which archive was created by this run.
##
## Environment settings here are execution-level settings only:
## - discovery/custom/test retain the validated deterministic-CUBLAS workspace
##   setting;
## - visualization forces a headless Matplotlib backend.
##
## Because `set -euo pipefail` is active, `finish` is reached only after the
## scientific module exits successfully.
# Capture one task after the wrapper has established PROJECT_ROOT.
task_execute() {
    local kind="$1" config_path="$2" plan module skip
    printf 'Project: %s\nConfiguration: %s\n' "$PROJECT_ROOT" "$config_path"
    if [[ ! -f "$config_path" ]]; then
        printf 'Configuration file does not exist: %s\n' "$config_path" >&2
        return 1
    fi
    plan="$(python -B "$PROJECT_ROOT/scripts/config_query.py" prepare "$kind" "$PROJECT_ROOT" "$config_path")"
    skip="$(python -B "$PROJECT_ROOT/scripts/config_query.py" field skip <<< "$plan")"
    if [[ "$skip" == true ]]; then
        return 0
    fi
    module="$(python -B "$PROJECT_ROOT/scripts/config_query.py" field module <<< "$plan")"
    case "$kind" in
        discovery|custom|test) export CUBLAS_WORKSPACE_CONFIG=:4096:8 ;;
        viz) export MPLBACKEND=Agg ;;
    esac
    python -m "$module" --mainDir "$PROJECT_ROOT" --config "$config_path"
    python -B "$PROJECT_ROOT/scripts/config_query.py" finish <<< "$plan"
}

## @brief Resolve user arguments, establish the release runtime environment, and
##        capture one task's stdout/stderr.
## @param kind Generic workflow category forwarded to `task_execute()`.
## @param task Stable task label used to construct the `.out` capture filename.
## @param default_config Project-relative YAML used when the user supplies no
##                       configuration override.
## @param ... Optional single user-supplied configuration path.  Relative paths
##            are resolved from PROJECT_ROOT; absolute paths are preserved.
## @return Status of `task_execute()` (including the scientific process status).
## @details
## Individual `run_XX_*.sh` files establish `PROJECT_ROOT`, source this file, and
## call this function.  The function accepts zero or one user configuration
## argument so reusable wrappers can target another DE/system without changing
## their Bash logic.
##
## Artifact directories are created before execution because the underlying
## training/testing guards may write configuration/log records before their own
## setup creates parents.  `PYTHONPATH` is rooted at the bundled `src/` tree so
## the package can be invoked directly without assuming an installed console
## command.
##
## Every invocation receives a unique UTC-timestamp/PID `.out` capture.  The
## `noclobber` creation step prevents accidental truncation if that name already
## exists.  `tee -a` mirrors combined stdout/stderr to the terminal and capture
## file; global `pipefail` preserves failures from `task_execute()`.
# Zero or one user argument: relative configuration paths are rooted at the project.
task_run() {
    local kind="$1" task="$2" default_config="$3"
    shift 3
    if (( $# > 1 )); then
        printf 'Usage: bash scripts/run_%s.sh [config-file]\n' "$task" >&2
        return 2
    fi
    cd "$PROJECT_ROOT"
    mkdir -p "$PROJECT_ROOT"/{datasets,checkpoints,figures,output,log_files}
    export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
    local selected="${1:-$default_config}" config_path log_path
    case "$selected" in
        /*) config_path="$selected" ;;
        *) config_path="$PROJECT_ROOT/$selected" ;;
    esac
    log_path="$PROJECT_ROOT/log_files/${task}_$(date -u +%Y%m%dT%H%M%S)_$$.out"
    # Never truncate a previous capture, even if a timestamp/PID is reused.
    (set -o noclobber; : > "$log_path")
    printf 'Captured stdout/stderr: %s\n' "$log_path"
    task_execute "$kind" "$config_path" 2>&1 | tee -a "$log_path"
}
