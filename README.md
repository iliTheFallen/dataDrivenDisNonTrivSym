# Data-driven Discovery of Intrinsic Lie point Symmetries of Differential Equation Systems

This self-contained project supplies the validated version-0.1.0 operator-theoretic workflow for discovering differential-equation symmetries and reproducing the manuscript numerical experiments. The YAML files shipped in `config/` the define default benchmark: the wave equation in two spatial dimensions, with manuscript-specific scientific settings. Reusable shell execution is equation-independent wherever reasonable.

## Layout

| Location | Contents |
|---|---|
| src/disNonTriSym/ | Authoritative package, including vendored torch_kan code |
| config/ | Input YAML experiment definitions |
| scripts/ | Scheduler-neutral Bash task wrappers and configuration/path helper |
| tests/ | Curated release-confidence tests |
| datasets/ | Generated shell, train/validation and integral-curve datasets |
| checkpoints/ | Discovery/custom archives and Lie-bracket result tensors |
| figures/ | Generated plots |
| output/ | Runtime JSON configuration records and application .log files |
| log_files/ | Wrapper-captured stdout and stderr, with .out filenames |

The five artifact directories are intentionally empty at construction. No development-tree generated products are shipped here. `RELEASE_MANIFEST.md` identifies the static release contents.

## Installation

Use Python 3.12 in an environment managed by you, then from this project root:

```bash
python -m pip install .
```

This installs the src-layout package and its direct dependencies. No dependency installation or package build was performed during bundle construction. `pyproject.toml` uses compatible constraints grounded in the observed validated software environment; it is not a full transitive environment lock. Closest environment matching uses the exact versions below.

For GPU execution, install a compatible PyTorch GPU build using the installation method appropriate for your platform, GPU and NVIDIA driver, then install this package. PyTorch's CUDA wheel/index choice is separate from the project metadata; the package does not encode a cluster-specific CUDA setup. CPU execution is supported by the existing applications (training/testing use gloo on CPU), but may take substantially longer. No environment activation or module loading is performed by the wrappers. Use the same Python executable/environment for installation and task execution.

The package requires numpy, torch, scipy, matplotlib (including mpl_toolkits), tqdm, PyYAML, torchdiffeq, findiff, psutil, qpth and torchviz. Unconditional torchviz and qpth imports remain dependencies even when graph rendering or older optimization features are unused. Graphviz's external executable is only needed for optional graph rendering. torchvision, torchaudio, imageio, scikit-learn and pygifsicle are not imported by retained source and are not direct release dependencies.

### Reference software environment

| Component | Observed validated-container version |
|---|---|
| Python | 3.12.12 |
| PyTorch | 2.9.1+cu126 |
| PyTorch CUDA build | 12.6 |
| CUDA runtime wheel (nvidia-cuda-runtime-cu12) | 12.6.77 |
| CUDA toolkit | Not reliably identified; nvcc unavailable in the inspected environment |
| numpy | 1.26.4 |
| matplotlib | 3.10.7 |
| scipy | 1.16.3 |
| tqdm | 4.67.1 |
| PyYAML | 6.0.3 |
| torchdiffeq | 0.2.5 |
| findiff | 0.12.2 |
| psutil | 7.2.1 |
| qpth | 0.0.18 |
| torchviz | 0.0.3 |

### Reference accelerator

| Component | Manuscript reference value |
|---|---|
| GPU/device model | TO BE FILLED BY AUTHOR |
| CUDA architecture / compute capability | TO BE FILLED BY AUTHOR |
| NVIDIA driver | TO BE FILLED BY AUTHOR |

The construction node was not used to infer manuscript hardware. Floating-point results may vary with GPU model, CUDA architecture, runtime/toolkit, NVIDIA driver, PyTorch/CUDA implementation and numerical libraries. Differences are expected to be small, but can affect least-significant digits and small details of an optimization trajectory. Bitwise-identical results across accelerator architectures are not promised.

## Lightweight tests

From the project root, in the installed Python 3.12 environment:

```bash
PYTHONPATH="$PWD/src:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"   python -B -m unittest discover -s tests -p 'test_*.py'
```

The tests use small fixtures for sequential checkpoints, generator selection, RSP, row-chunk configuration and scalar diagnostics. They do not run the manuscript training or consume manuscript datasets. The RSP memory suite includes a small CUDA check when CUDA is available. Including `tests/` on PYTHONPATH supports shared fixtures imported as top-level test modules. Passing these tests establishes software confidence, not scientific validation of a new experiment.

## Run one task or supply another YAML

From any caller directory, invoke a wrapper by its path, for example from this project root:

```bash
bash scripts/run_02_sequential_discovery.sh
bash scripts/run_02_sequential_discovery.sh config/train_otherDE.yaml
bash scripts/run_03_fit_custGen.sh config/train_custGen_otherDE.yaml
bash scripts/run_16_lie_bracket_closure.sh config/test_otherDE.yaml
```

Every individual task accepts zero or one configuration argument. No argument selects its manuscript default. Relative YAML paths are resolved relative to this project root; absolute YAML paths are accepted. The alternate files in these examples are user-supplied, not included defaults. Additional positional arguments are rejected. Settings, equation identities, generator counts, target generators, sample domains, integration settings and filenames come from YAML and the application's defaults, not Bash.

The wrappers cd to the root, set an absolute src PYTHONPATH, create artifact directories, check the YAML and prerequisites, protect outputs, and call the existing modules with explicit `--mainDir` and `--config`. YAML must use the existing two-level ConfigMgr format with unique option names. Alternate configurations must keep generated products within the directory categories above; absolute upstream input paths may be supplied. Unsupported application modes fail clearly rather than being inferred from a wrapper filename.

## Complete default pipeline

```bash
bash scripts/run_all.sh
```

This runs the sixteen individual wrappers in manuscript order; it does not duplicate their Python invocation logic. Tasks are computationally substantial; run them only in an environment with resources appropriate for the experiment. Construction validation did not run this pipeline.

| Task wrapper | Default YAML |
|---|---|
| scripts/run_01_generate_eqn_shell.sh | config/datagen_eqnShell.yaml |
| scripts/run_02_sequential_discovery.sh | config/train.yaml |
| scripts/run_03_fit_custGen.sh | config/train_custSymGen.yaml |
| scripts/run_04_discovered_curves_regime1.sh | config/datagen_disGens_regime1.yaml |
| scripts/run_05_discovered_curves_regime2.sh | config/datagen_disGens_regime2.yaml |
| scripts/run_06_discovered_curves_regime3.sh | config/datagen_disGens_regime3.yaml |
| scripts/run_07_known_curves_near.sh | config/datagen_knownGen_near.yaml |
| scripts/run_08_known_curves_far.sh | config/datagen_knownGen_far.yaml |
| scripts/run_09_approx_curves_near.sh | config/datagen_custSymGen_near.yaml |
| scripts/run_10_approx_curves_far.sh | config/datagen_custSymGen_far.yaml |
| scripts/run_11_plot_discovered_regime1.sh | config/viz_integ2D_disGens_regime1.yaml |
| scripts/run_12_plot_discovered_regime2.sh | config/viz_integ2D_disGens_regime2.yaml |
| scripts/run_13_plot_discovered_regime3.sh | config/viz_integ2D_disGens_regime3.yaml |
| scripts/run_14_plot_customGen_near.sh | config/viz_custSymGen2D_near.yaml |
| scripts/run_15_plot_customGen_far.sh | config/viz_custSymGen2D_far.yaml |
| scripts/run_16_lie_bracket_closure.sh | config/test.yaml |

The dependency order is shell data → sequential discovery → custom fit. Recovered curves consume discovery; analytical curves have no checkpoint prerequisite in the default YAML; approximated curves consume discovery plus the custom archive. Plots consume their corresponding curve datasets. Closure consumes discovery plus the training and held-out validation datasets.

Sequential and custom producers snapshot immediate checkpoint subdirectories, identify exactly one new candidate archive after successful application completion, validate its format/required files, and rename it to `checkpoints/discovered_generators/` or `checkpoints/custom_generator_approximation/`. No symbolic links, archive-content edits, trainer-name changes or runtime YAML rewriting are used. Final native discovery names can vary across fresh runs; downstream configs use the stable canonical paths. An ambiguous or incomplete archive stops normalization. Run producers serially in a given project; independent experiments should use separate project copies.

Expected manuscript products: one full shell dataset plus training and validation datasets; a completed sequential archive and a custom-fit archive; three recovered curve datasets and four analytical/approximated near/far datasets; eleven recovered-generator PDF files and two comparison PDFs; training/fitting/testing JSON records and application logs; a Lie-bracket closure tensor result under checkpoints/; and per-invocation .out captures. Data generation and visualization print resolved settings but do not emit runtime JSON.

### Reruns and collision policy

A complete configured shell dataset set is reused successfully; a partial set fails and is not regenerated over. Existing canonical checkpoint directories, native checkpoint-name collisions, curve outputs, intended plot files, runtime JSON/application logs or test result tensors cause a clear failure before application execution. Recovered plot checks include the actual `_vecFi#<original index + 1>` files, rather than only the configured unsuffixed basename. Each invocation gets a timestamp/PID .out name, which is also protected from truncation. Failed-task captures remain available. Nonzero Python status propagates through tee with pipefail.

For an intentional fresh rerun, first move/remove the relevant generated products yourself, or use a separate copy of the static project. No wrapper deletes files or performs automatic cleanup. A failed producer may leave native checkpoints and runtime records; inspect and move/remove those intentionally before retrying.

### Configuration and logging semantics

- Inputs: `config/*.yaml`.
- Runtime-resolved records from existing training/testing applications: `output/*.json`.
- Application `_logFile` records: `output/*.log`.
- Captured standard output AND standard error from wrappers: `log_files/*.out`.

Application .log files are never renamed to .out. The closure bookkeeping path is independently mapped from output/ to checkpoints/ in test.yaml. Existing path behaviors are preserved: curve checkpoint loading relies on cwd (wrappers cd), runtime JSON saving requires its parent first (wrappers create it), and missing YAML would otherwise be silently skipped (wrappers require it).

For recovered plotting, the existing application splits the full output path on a period. Keep the resolved project and figure directory paths free of periods, with one filename extension. The helper fails clearly on this path restriction rather than modifying scientific source.

## Scheduler-neutral / SLURM execution

Scripts contain no scheduler directives, account/partition choices, module loads, container commands, or site-specific environment activation. They work in a normal shell, an allocated SLURM shell, or a user-written sbatch script. In your own submission script, establish your environment and allocation, then invoke `bash /path/to/project/scripts/run_all.sh` or an individual wrapper. Choose resources and scheduler options locally; no institution-specific settings are supplied.

Training/fitting/testing wrappers preserve `CUBLAS_WORKSPACE_CONFIG=:4096:8`; visualization sets `MPLBACKEND=Agg`. Existing single-process default distributed settings and per-task localhost ports remain in YAML. Avoid running tasks with colliding ports simultaneously.

## Reproducibility and reference data

The equation-shell dataset is produced by the validated generic random shell-sampling procedure. The RNG state used to generate the exact manuscript shell dataset was not preserved. Fresh regeneration follows the same validated procedure but is NOT expected to reproduce identical samples bit-for-bit. The earlier generation task is not seeded by the later training task's configured seed. Stochastic fresh sampling is part of methodological reproduction, not an error or failure.

### Route A: exact validated input datasets

For the closest numerical reproduction of reported manuscript results, use the validated full/train/validation datasets supplied with the final archival release. The author may add them after this construction stage. When the complete configured set is present, the first wrapper detects it, skips shell regeneration, and the pipeline uses those exact inputs. This construction-stage project currently contains no reference data. Even with exact inputs, floating-point/environment differences can affect output as described above.

### Route B: complete fresh-data regeneration

Start with empty datasets/, checkpoints/, figures/, output/ and log_files/, then run `bash scripts/run_all.sh`. This reproduces the complete sampling, discovery, approximation, curve-generation, visualization and closure workflow with a new random shell sample; it need not reproduce manuscript values bitwise. The author may separately add selected reference products later; they are not prerequisites for this route.

## Adapting the workflow to a different DE system

The release separates reusable infrastructure from benchmark-specific experiment orchestration. Where the new equation is already supported, the package infrastructure, installation, ConfigMgr, generation/training/fitting/visualization/testing entry points, canonical checkpoint conventions, logging, scheduler-neutral execution and optional YAML override mechanism normally stay unchanged. Supply scientifically appropriate replacement YAML to the same generic wrappers.

The present experiment divides recovered generators into three integration/visualization regimes. Its `datagen_disGens_regime1.yaml`, `datagen_disGens_regime2.yaml`, `datagen_disGens_regime3.yaml` and `viz_integ2D_disGens_regime1.yaml`, `viz_integ2D_disGens_regime2.yaml`, `viz_integ2D_disGens_regime3.yaml` encode that structure. The corresponding thin wrappers run_04, run_05, run_06, run_11, run_12 and run_13, and default run_all.sh, may need replacement/adaptation if a different system needs different regimes. Scientific values still live in YAML, including in these benchmark-oriented wrappers.

Manuscript known/custom-generator YAML may likewise be replaced when the comparison generator changes. The generic run_03_fit_custGen.sh, run_07_known_curves_near.sh, run_08_known_curves_far.sh, run_09_approx_curves_near.sh, run_10_approx_curves_far.sh, run_14_plot_customGen_near.sh and run_15_plot_customGen_far.sh are reusable with replacement YAML. DE-specific equation definitions, factory registration and analytical known-generator implementations require corresponding Python additions if not already present. Not every new DE can be supported by YAML alone. Keep reusable execution machinery unchanged where possible while changing experiment definitions when scientifically necessary.

The legacy standalone optimization-based methodology is retained as documented reference source but is not exposed as a reproduction task. symmetry_optimizer.py remains required: the current SymOptimKANDict inherits its shared infrastructure.
