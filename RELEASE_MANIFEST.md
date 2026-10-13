# Static release manifest

Release/package version 0.1.0. The release source is the author-validated implementation used for the manuscript numerical workflow. Release packaging and documentation changes did not alter scientific Python behavior.

## Packaging and documentation

- pyproject.toml: setuptools/PEP 621 src-layout metadata and direct dependency constraints grounded in the validated software environment; clean installation has been validated.
- README.md: reviewer installation/execution, software environment, two reproduction routes, directory/log semantics, scheduler-neutral use and different-DE guidance.
- RELEASE_MANIFEST.md: this static inventory.
- LICENSE: no LICENSE file is included in this release; no license text was fabricated.

## Source package

The 72 release Python files under src/disNonTriSym/ retain the author-validated implementation, including package initializers, config/, data/ and data/gen/, eqn/, model/ and model/torch_kan/, scripts/, trainTest/ and utils/. SymOptimKANDict -> SymmetryOptimizer remains intact, and symmetry_optimizer.py and its legacy/reference documentation are retained. No legacy standalone route is exposed by the wrappers.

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

The defaults define the manuscript 2D wave benchmark, including the reference-run recovered-generator regime assignments. Release paths use canonical checkpoint consumers; validated scientific settings and active plotting styles are preserved.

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

- `run`: Code Ocean platform adapter. It verifies the exact three archived reference inputs supplied through `/data`, reconstructs the validated project-local layout in a fresh `/scratch` working tree, dispatches either the complete workflow or a selected target together with its prerequisites, and copies persistent products to `/results`.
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

## Reference input datasets

The following included files are the exact validated equation-shell full/train/validation inputs used for the reported numerical experiments. Their paths follow `config/datagen_eqnShell.yaml` and the existing generation split-naming semantics. The complete set allows Task 1 to skip regeneration; a partial set causes a failure.

| Path | Bytes | SHA-256 |
|---|---:|---|
| `datasets/waveEqn2D_rndFiberCOO_dom_p3xp1emin1Xp36xp1emin2Xt250x256emin3_eps1e2xran_fs1Xbs8k_c1.npy` | 24237704 | `14ebf7af03abdc2d42d30bb954a450b609bd294192c6d5dc0b3d9c94c74d14ad` |
| `datasets/waveEqn2D_rndFiberCOO_dom_p3xp1emin1Xp36xp1emin2Xt250x256emin3_eps1e2xran_fs1Xbs8k_c1_train.npy` | 19390232 | `07983349585eee9b66aef64fbf53a274c486d9c842c7a895230e9d83c5f6db84` |
| `datasets/waveEqn2D_rndFiberCOO_dom_p3xp1emin1Xp36xp1emin2Xt250x256emin3_eps1e2xran_fs1Xbs8k_c1_valid.npy` | 4847600 | `83aa49b7ef4a3243d27fb5bb12df61212620b5f60f0a0d1e828ed6d6cbb07cd9` |

In the standalone release these files occupy `datasets/` exactly as listed above. In the Code Ocean capsule, the same three files are supplied through `/data`; the top-level `run` adapter verifies their recorded SHA-256 hashes and stages them into the temporary project's `datasets/` directory before invoking the unchanged release wrappers.

## Generated artifacts

These products are generated on demand and are not included in the release distribution:

| Directory | Generated contents |
|---|---|
| checkpoints/ | Sequential-discovery and custom-generator archives; Lie-bracket result tensors |
| figures/ | Recovered-generator and analytical/approximated comparison figures |
| output/ | Runtime-resolved JSON configuration records and application .log files |
| log_files/ | Wrapper-captured standard output/error, using .out filenames |

The wrappers create these directories automatically when needed, so Git need not track them when empty. Integral-curve datasets and any intentionally regenerated shell inputs are produced under datasets/. Locally generated validation products are distinct from the distributed reference inputs; reviewers generate checkpoints, figures and runtime records themselves.

Within Code Ocean, `run` copies these generated categories from the temporary working tree to `/results/all/` for the complete workflow or `/results/task_XX/` for a targeted reproduction. Separate `run` invocations use independent staged projects and do not implicitly resume one another.

## Release validation

- Clean Python 3.12 installation with `python -m pip install .` succeeded, installing the package and declared dependencies.
- Package/application imports succeeded from outside the project tree.
- Curated release-confidence suite: 57 tests run, 1 skipped, overall OK.
- All sixteen individual default workflow tasks completed successfully in dependency order using a fresh stochastic equation-shell dataset.
- The fresh-data run validated the methodology/software workflow. Numerical values differed from the reference run as expected from new sampling; bitwise-identical numerical results are not claimed.

For fresh regeneration, README.md documents inspection of discovered speed-tail ratios before recovered-curve/visualization tasks and coordinated regime assignment changes when necessary. Shipped defaults preserve the reference grouping.

## Exclusions

The release distribution excludes caches and bytecode, notebook checkpoints/notebooks, macOS debris, personal cluster/SLURM/container launch scripts, Git metadata, development audit/preflight/design reports, secondary/matlab work, stale archives/dist/build products, and historical/generated checkpoints, figures, runtime JSON/application logs and .out captures. The supplied reference input datasets are included. Existing local generated products are not part of this static release inventory.
