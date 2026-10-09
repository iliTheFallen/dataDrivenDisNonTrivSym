#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source "$PROJECT_ROOT/scripts/common.sh"
task_run "shell" "01_generate_eqn_shell" "config/datagen_eqnShell.yaml" "$@"
