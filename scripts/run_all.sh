#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT_ROOT"
if (( $# != 0 )); then
    printf 'Usage: bash scripts/run_all.sh (Nature Communications defaults)\n' >&2
    exit 2
fi
mkdir -p "$PROJECT_ROOT"/{datasets,checkpoints,figures,output,log_files}
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
LOG_PATH="$PROJECT_ROOT/log_files/run_all_$(date -u +%Y%m%dT%H%M%S)_$$.out"
(set -o noclobber; : > "$LOG_PATH")
printf 'Captured pipeline stdout/stderr: %s\n' "$LOG_PATH"
run_pipeline() {
    bash "$PROJECT_ROOT/scripts/run_01_generate_eqn_shell.sh"
    bash "$PROJECT_ROOT/scripts/run_02_sequential_discovery.sh"
    bash "$PROJECT_ROOT/scripts/run_03_fit_custGen.sh"
    bash "$PROJECT_ROOT/scripts/run_04_discovered_curves_regime1.sh"
    bash "$PROJECT_ROOT/scripts/run_05_discovered_curves_regime2.sh"
    bash "$PROJECT_ROOT/scripts/run_06_discovered_curves_regime3.sh"
    bash "$PROJECT_ROOT/scripts/run_07_known_curves_near.sh"
    bash "$PROJECT_ROOT/scripts/run_08_known_curves_far.sh"
    bash "$PROJECT_ROOT/scripts/run_09_approx_curves_near.sh"
    bash "$PROJECT_ROOT/scripts/run_10_approx_curves_far.sh"
    bash "$PROJECT_ROOT/scripts/run_11_plot_discovered_regime1.sh"
    bash "$PROJECT_ROOT/scripts/run_12_plot_discovered_regime2.sh"
    bash "$PROJECT_ROOT/scripts/run_13_plot_discovered_regime3.sh"
    bash "$PROJECT_ROOT/scripts/run_14_plot_customGen_near.sh"
    bash "$PROJECT_ROOT/scripts/run_15_plot_customGen_far.sh"
    bash "$PROJECT_ROOT/scripts/run_16_lie_bracket_closure.sh"
}
run_pipeline 2>&1 | tee -a "$LOG_PATH"
