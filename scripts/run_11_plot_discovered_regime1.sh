#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$PROJECT_ROOT/scripts/common.sh"
task_run "viz" "11_plot_discovered_regime1" "config/viz_integ2D_disGens_regime1.yaml" "$@"
