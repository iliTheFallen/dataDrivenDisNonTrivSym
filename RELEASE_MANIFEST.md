# Static release manifest

Source provenance: exact copies of the current authoritative validated version-0.1.01 development working tree, including its uncommitted validated implementation. No scientific Python behavior was changed. This provenance designation comes from the author; it is not a new scientific validation run.

## Packaging and documentation

- pyproject.toml: new setuptools/PEP 621 src-layout metadata based on source imports and inspected validated-container software, not the development pyproject.
- README.md: reviewer installation/execution, software environment, two reproduction routes, directory/log semantics, scheduler-neutral use and different-DE guidance.
- RELEASE_MANIFEST.md: this static inventory.
- LICENSE: not included because no authoritative LICENSE file exists in the development project root. No license text was fabricated.

## Source package

All 72 authoritative Python files under src/disNonTriSym/ are retained byte-for-byte, including package initializers, config/, data/ and data/gen/, eqn/, model/ and model/torch_kan/, scripts/, trainTest/ and utils/. SymOptimKANDict -> SymmetryOptimizer remains intact, and symmetry_optimizer.py and its legacy/reference documentation are retained. No legacy standalone route is exposed by the wrappers.

## Sixteen default YAML configurations

- config/datagen_eqnShell.yaml
- config/train.yaml
- config/train_custSymGen.yaml
- config/test.yaml
- config/datagen_disGens_regime1.yaml
- config/viz_integ2D_disGens_regime1.yaml
- config/datagen_disGens_regime2.yaml
- config/viz_integ2D_disGens_regime2.yaml
- config/datagen_disGens_regime3.yaml
- config/viz_integ2D_disGens_regime3.yaml
- config/datagen_knownGen_near.yaml
- config/datagen_custSymGen_near.yaml
- config/viz_custSymGen2D_near.yaml
- config/datagen_knownGen_far.yaml
- config/datagen_custSymGen_far.yaml
- config/viz_custSymGen2D_far.yaml

The defaults define the manuscript 2D wave benchmark. Differences from their authoritative bases are limited to requested task variants, release paths/canonical checkpoint consumers, and correction of demonstrably stale style comments (active styles preserved).

## Sixteen task wrappers

- scripts/run_01_generate_eqn_shell.sh
- scripts/run_02_sequential_discovery.sh
- scripts/run_03_fit_custGen.sh
- scripts/run_04_discovered_curves_regime1.sh
- scripts/run_05_discovered_curves_regime2.sh
- scripts/run_06_discovered_curves_regime3.sh
- scripts/run_07_known_curves_near.sh
- scripts/run_08_known_curves_far.sh
- scripts/run_09_approx_curves_near.sh
- scripts/run_10_approx_curves_far.sh
- scripts/run_11_plot_discovered_regime1.sh
- scripts/run_12_plot_discovered_regime2.sh
- scripts/run_13_plot_discovered_regime3.sh
- scripts/run_14_plot_customGen_near.sh
- scripts/run_15_plot_customGen_far.sh
- scripts/run_16_lie_bracket_closure.sh

## Orchestration and helpers

- scripts/run_all.sh: invokes all sixteen defaults in manuscript order.
- scripts/common.sh: root resolution support, optional config arguments, application invocation/environment and stdout/stderr capture.
- scripts/config_query.py: uses ConfigMgr, checks configuration-driven paths/collisions, snapshots directories, validates saved checkpoint structure, and normalizes a newly completed archive by rename only.

## Curated tests

- tests/__init__.py
- tests/test_sequential_checkpoints.py
- tests/test_discovered_generator_selection.py
- tests/test_visualization_generator_selection.py
- tests/test_rank_stabilization_preflight.py
- tests/test_rsp_memory_scaling.py
- tests/test_row_chunk_config.py
- tests/test_scalar_step_diagnostics.py

## Empty artifact directories

- datasets/
- checkpoints/
- figures/
- output/
- log_files/

These directories are intentionally NOT populated during construction. Reproduction runs populate them, and/or the author later adds selected validated reference inputs. No existing development datasets, models, plots, logs or runtime records were inspected, copied or processed for this construction. No checksums for absent artifacts are claimed.

Excluded: caches/bytecode, notebook checkpoints/notebooks, macOS debris, personal cluster/container scripts, Git metadata, development audit/preflight/design reports, secondary/matlab work, stale archives and dist products, all historical scientific outputs. No wheel/sdist was built; no scientific task or notebook was run.
