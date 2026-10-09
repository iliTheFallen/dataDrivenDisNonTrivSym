#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$PROJECT_ROOT/scripts/common.sh"
task_run "viz" "15_plot_customGen_far" "config/viz_custSymGen2D_far.yaml" "$@"
