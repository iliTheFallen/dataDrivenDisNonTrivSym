# Data-driven Discovery of Intrinsic Lie point Symmetries of Differential Equation Systems

This self-contained project supplies the author-validated release version 0.1.0 operator-theoretic workflow for discovering differential-equation symmetries and reproducing the manuscript numerical experiments. The YAML files shipped in `config/` define the default benchmark: the wave equation in two spatial dimensions, with manuscript-specific scientific settings. Reusable shell execution is equation-independent wherever reasonable.

## Layout

| Location | Contents |
|---|---|
| src/disNonTriSym/ | Authoritative package, including vendored torch_kan code |
| config/ | Input YAML experiment definitions |
| scripts/ | Scheduler-neutral Bash task wrappers and configuration/path helper |
| tests/ | Curated release-confidence tests |
| datasets/ | Supplied validated reference shell full/train/validation inputs; curve datasets generated during execution |
| checkpoints/ | Discovery/custom archives and Lie-bracket result tensors |
| figures/ | Generated plots |
| output/ | Runtime JSON configuration records and application .log files |
| log_files/ | Wrapper-captured stdout and stderr, with .out filenames |

`datasets/` contains the supplied exact validated reference input datasets. The wrappers automatically create `datasets/`, `checkpoints/`, `figures/`, `output/` and `log_files/` when needed; Git does not need to track empty generated-artifact directories. Generated checkpoints, figures, runtime JSON, application logs and wrapper .out captures are not distributed with the release: reviewers generate these products themselves. `RELEASE_MANIFEST.md` lists the release contents and reference dataset checksums.

## Installation

Use Python 3.12 in an environment managed by you, then from this project root:

```bash
python -m pip install .
```

Clean installation with this command succeeded in a fresh Python 3.12 environment, installing the src-layout package and its declared dependencies. Package/application imports were also verified from outside the project tree. `pyproject.toml` specifies direct dependencies with compatible constraints grounded in the validated software environment; it is not a full transitive environment lock. Closest environment matching uses the exact versions below.

Task wrappers intentionally prepend the repository's own `src/` tree to `PYTHONPATH`, so scientific execution uses the exact source shipped in the release while the installed environment supplies dependencies.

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
| GPU/device model | A100-SXM4-80GB |
| CUDA architecture / compute capability | sm\_80 / 8.0 |
| NVIDIA driver | 580.95.05 |

The reference accelerator values above correspond to the manuscript reference run. Floating-point results may vary with GPU model, CUDA architecture, runtime/toolkit, NVIDIA driver, PyTorch/CUDA implementation and numerical libraries. Differences are expected to be small, but can affect least-significant digits and small details of an optimization trajectory. Bitwise-identical results across accelerator architectures are not promised.

## Lightweight tests

From the project root, in the installed Python 3.12 environment:

```bash
PYTHONPATH="$PWD/src:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}" \
  python -B -m unittest discover -s tests -p 'test_*.py'
```

The documented command was run successfully in the clean Python 3.12 environment:

```text
Ran 57 tests
OK (skipped=1)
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

This runs the sixteen individual wrappers in manuscript order; it does not duplicate their Python invocation logic. All sixteen default workflow tasks were successfully validated task-by-task in dependency order using a fresh stochastic equation-shell dataset. RSP stabilized at eleven generators, discovery recovered eleven and exhausted cleanly at generator twelve, and custom fitting, all curve/figure tasks and Lie-bracket closure succeeded. This validates the method/software workflow, without promising bitwise-identical reference values.

For Route A, `run_all.sh` is straightforward with the supplied reference inputs. For Route B, first proceed task-by-task through discovery and inspect speed-tail ratios before recovered curve generation, as described below. Tasks are computationally substantial; run them only in an environment with resources appropriate for the experiment.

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

### Code Ocean capsule execution

The Code Ocean capsule preserves the validated release source and configuration without modifying the scientific Python code, YAML files, or task wrappers. In the capsule, the release source, configuration, scripts, tests and documentation are stored under `/code`, while the three validated reference input datasets are supplied through Code Ocean's `/data` area.

The top-level executable `run` is a Code Ocean platform adapter. It creates a fresh project under `/scratch`, copies the release from `/code`, verifies the exact three Route-A reference datasets from `/data` against their recorded SHA-256 checksums, places them in the staged project's `datasets/` directory, and then invokes the unchanged release wrappers from that temporary project root. The staged project path is kept compatible with the existing recovered-plot path restriction documented above.

For the complete reference workflow, use any of:

```bash
./run
./run all
./run 17
```

All three forms delegate to the existing `scripts/run_all.sh`. To reproduce one target together with the prerequisites required from a clean Code Ocean state, use:

```bash
./run N
```

where `N` is a task number from 1 through 16. For example, `./run 11` executes Tasks 1, 2, 4 and 11. Each invocation creates a new staged project, so targeted `./run N` calls are **independent reproductions**, not continuation/resume commands that reuse a previous Code Ocean run.

Generated `datasets/`, `checkpoints/`, `figures/`, `output/` and `log_files/` are copied from the staged project into `/results/all/` for the complete workflow or `/results/task_XX/` for a targeted run. Existing result labels are rejected rather than merged. If a scientific task fails, downstream tasks stop and available partial artifacts are copied when possible while preserving the original nonzero workflow status. If the scientific workflow succeeds but persistent-result publication fails, `run` returns a nonzero status rather than reporting success.

The `/scratch` staging area is only a platform-specific execution workspace; it does not define a second scientific workflow. Outside Code Ocean, use the task wrappers and `run_all.sh` exactly as documented elsewhere in this README.

For Route A, the supplied `/data` inputs make the default Code Ocean workflow deterministic with respect to the archived reference dataset selection: Task 1 sees the complete validated set and skips regeneration. For Route B, the speed-tail/regime inspection described below still requires a retained working project if the reviewer wants to inspect a newly discovered basis and then continue that **same** fresh-data realization. Separate targeted `./run N` invocations do not share checkpoints or generated datasets with one another.

## Reproducibility and reference data

The equation-shell dataset is produced by the validated generic random shell-sampling procedure. The RNG state used to generate the exact manuscript shell dataset was not preserved. Fresh regeneration follows the same validated procedure but is NOT expected to reproduce identical samples bit-for-bit. The earlier generation task is not seeded by the later training task's configured seed. Stochastic fresh sampling is part of methodological reproduction, not an error or failure.

### Code Ocean hardware and numerical reproducibility

The reference numerical results and figures reported for this benchmark were obtained on an NVIDIA A100-SXM4-80GB GPU. At the time of capsule validation, the public Code Ocean execution environment provided an NVIDIA Tesla T4 with approximately 15 GB of GPU memory. To fit the production response-operator construction within this smaller device memory, the Code Ocean configuration uses a row chunk size of 128, rather than 512 as in the reference calculation.

The sequential discovery procedure is numerically sensitive to floating-point and batching details. Therefore, changes in GPU architecture and memory-adapted batching can lead to a different numerical realization of the same recovered symmetry space. Individual generator diagnostics, the ordering or orientation of recovered basis elements, and downstream benchmark figures may consequently differ slightly from the reference results.

In the complete validated Code Ocean run, all 16 release tasks completed successfully and the generated artifacts were published to the persistent results area. The scientific structure of the discovery was preserved: 11 intrinsic generators were recovered, generator 12 terminated by clean exhaustion of the novelty-restricted space, and the speed-tail grouping retained the same 4/4/3 organization used by the supplied regime configurations (generators 1--4, 5--8, and 9--11, respectively). The subsequent custom-generator approximation, integral-curve generation and visualization, and Lie-bracket closure validation also completed successfully. Thus these hardware-dependent numerical differences do not alter the dimensionality, regime structure, or scientific conclusions of the benchmark.

### Route A: exact validated input datasets

This release includes the exact validated equation-shell full/train/validation datasets used for the reported numerical experiments under `datasets/`; their filenames, byte sizes and SHA-256 checksums are listed in `RELEASE_MANIFEST.md`. These inputs provide the closest numerical reproduction of the reported experiment.

`run_01_generate_eqn_shell.sh` checks the complete configured set. When all expected files exist as regular files, Task 1 skips regeneration and downstream tasks use those exact inputs. A partial set causes a failure rather than mixing reference and freshly generated data. The shipped three recovered-generator regime assignments are the manuscript/reference-run grouping. Even with exact inputs, least-significant numerical differences may occur across hardware/CUDA/PyTorch environments.

### Route B: complete fresh-data regeneration

To reproduce the method with fresh data, intentionally move/remove the complete reference dataset set and prepare a fresh workspace without previous generated products. Execute tasks individually through sequential discovery:

```bash
bash scripts/run_01_generate_eqn_shell.sh
bash scripts/run_02_sequential_discovery.sh
```

Fresh stochastic sampling need not reproduce the exact learned numerical basis, basis ordering or diagnostic values of the reference run. **After discovery, inspect the resulting speed-tail ratios before generating recovered integral curves (Tasks 4–6) and their figures (Tasks 11–13).** The speed-tail transition and appropriate generator grouping can differ with newly sampled data.

If assignments need adjustment for that fresh run, update them consistently in BOTH the curve-generation and matching visualization configurations:

```text
config/datagen_disGens_regime1.yaml
config/datagen_disGens_regime2.yaml
config/datagen_disGens_regime3.yaml
config/viz_integ2D_disGens_regime1.yaml
config/viz_integ2D_disGens_regime2.yaml
config/viz_integ2D_disGens_regime3.yaml
```

The YAML values shipped in this release remain the authoritative reference grouping; no temporary fresh-data grouping is prescribed here. Continue the current run with the remaining individual wrappers in dependency order after verifying the regimes. Prefer this inspection step over blindly invoking `run_all.sh` from the start with new samples. `run_all.sh` is appropriate for a complete run once the assignments have been verified, especially Route A; it does not bypass collision protections or resume over existing products. Prepare any intentional complete rerun as described above.

This route reproduces the validated sampling, discovery, approximation, curve-generation, visualization and closure method. Stochastic differences from the reference run are expected and are not a reproduction failure or a claim of bitwise reproducibility.

## Adapting the workflow to a different DE system

The release separates reusable infrastructure from benchmark-specific experiment orchestration. Where the new equation is already supported, the package infrastructure, installation, ConfigMgr, generation/training/fitting/visualization/testing entry points, canonical checkpoint conventions, logging, scheduler-neutral execution and optional YAML override mechanism normally stay unchanged. Supply scientifically appropriate replacement YAML to the same generic wrappers.

The present experiment divides recovered generators into three integration/visualization regimes. Its `datagen_disGens_regime1.yaml`, `datagen_disGens_regime2.yaml`, `datagen_disGens_regime3.yaml` and `viz_integ2D_disGens_regime1.yaml`, `viz_integ2D_disGens_regime2.yaml`, `viz_integ2D_disGens_regime3.yaml` encode that structure. The corresponding thin wrappers run_04, run_05, run_06, run_11, run_12 and run_13, and default run_all.sh, may need replacement/adaptation if a different system needs different regimes. Scientific values still live in YAML, including in these benchmark-oriented wrappers.

Manuscript known/custom-generator YAML may likewise be replaced when the comparison generator changes. The generic run_03_fit_custGen.sh, run_07_known_curves_near.sh, run_08_known_curves_far.sh, run_09_approx_curves_near.sh, run_10_approx_curves_far.sh, run_14_plot_customGen_near.sh and run_15_plot_customGen_far.sh are reusable with replacement YAML. DE-specific equation definitions, factory registration and analytical known-generator implementations require corresponding Python additions if not already present. Not every new DE can be supported by YAML alone. Keep reusable execution machinery unchanged where possible while changing experiment definitions when scientifically necessary.

The legacy standalone optimization-based methodology is retained as documented reference source but is not exposed as a reproduction task. symmetry_optimizer.py remains required: the current SymOptimKANDict inherits its shared infrastructure.
