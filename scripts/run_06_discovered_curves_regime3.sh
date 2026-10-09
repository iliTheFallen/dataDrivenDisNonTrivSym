#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$PROJECT_ROOT/scripts/common.sh"
task_run "curves" "06_discovered_curves_regime3" "config/datagen_disGens_regime3.yaml" "$@"
