"""@file config_query.py
@brief Configuration-aware preflight/postflight helper for release task wrappers.
@details
This module is the configuration/artifact counterpart to ``common.sh``.  The
visible ``run_XX_*.sh`` wrappers deliberately contain almost no scientific
logic; instead, they call this helper before and after the real application.

The helper's lifecycle is:

1. ``prepare()`` resolves the selected YAML through the application's own
   ``ConfigMgr`` and registered dataclasses, so wrapper checks see the same
   defaults/option semantics as the scientific program.
2. It derives configured input/output paths, validates upstream prerequisites,
   rejects output collisions, and records any state needed after the run (most
   importantly the pre-run checkpoint-directory snapshot for producer tasks).
3. The resulting JSON-compatible execution plan is passed to Bash.  Bash invokes
   the scientific module named by the plan.
4. Only after a successful application exit, ``finish()`` verifies the expected
   products.  Discovery/custom producer tasks additionally identify the single
   checkpoint archive created by that invocation, validate its structure, and
   rename the directory to a stable release name.

This module does **not** train/evaluate models, generate samples, integrate vector
fields, compute Lie brackets, edit YAML, edit checkpoint contents, or impose a
particular DE system.  Scientific choices remain in configuration.  Apart from
creating required output parent directories during preflight, the only
persistent filesystem mutation unique to this helper is the post-run rename of
an already completed checkpoint directory.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch
import yaml


## @var MODULES
## @brief Map generic release task kinds to the existing scientific Python entry points.
## @details
## Multiple release tasks intentionally share one application module: both shell and
## curve generation use ``data_gen``; discovery and custom fitting use
## ``train_symGen``.  The selected YAML chooses the application mode and scientific
## content.  Keeping this mapping generic prevents wrappers from encoding DE-specific
## module choices.
MODULES = {
    "shell": "disNonTriSym.scripts.data_gen",
    "curves": "disNonTriSym.scripts.data_gen",
    "discovery": "disNonTriSym.scripts.train_symGen",
    "custom": "disNonTriSym.scripts.train_symGen",
    "viz": "disNonTriSym.scripts.viz_data",
    "test": "disNonTriSym.scripts.test_symGen",
}


def resolved_config(kind, root, config):
    """@brief Resolve one explicit YAML with the application's own ConfigMgr.
    @param kind Generic release task category used only to select the same
                configuration dataclasses registered by the corresponding
                application entry point.
    @param root Absolute release project directory supplied as ``--mainDir``.
    @param config Existing YAML path; the caller has already resolved relative
                  paths against the project root.
    @return The argparse-style namespace produced by ``ConfigMgr.prepInpArgs``.
    @throws ValueError If the YAML is not the expected two-level mapping or if
                       an option name appears in more than one section.
    @details
    This is intentionally not an independent YAML interpretation layer.  The
    helper registers the same dataclasses used by data generation,
    training/testing, or visualization and temporarily supplies ``sys.argv`` so
    ``ConfigMgr`` performs its normal merge of explicit YAML values and dataclass
    defaults.  Consequently prerequisite/path checks are based on the same
    resolved settings that the real application will receive.

    The preliminary YAML shape/duplicate-key scan catches ambiguous release
    inputs before ``ConfigMgr``'s section search can silently choose among them.
    ``saveConfig`` is never called here and no application ``main`` routine is
    executed.
    """
    from disNonTriSym.config.config_mgr import ConfigMgr

    document = yaml.full_load(Path(config).read_text())
    if not isinstance(document, dict):
        raise ValueError("Configuration must contain YAML sections of options.")
    keys = set()
    for section in document.values():
        if not isinstance(section, dict):
            raise ValueError("Configuration requires two-level YAML mappings.")
        for key in section:
            if key in keys:
                raise ValueError(f"Duplicate configuration option: {key}")
            keys.add(key)
    manager = ConfigMgr()
    if kind == "viz":
        from disNonTriSym.config.visualization_conf import VisualizationConfig
        configs = [VisualizationConfig()]
    else:
        from disNonTriSym.config.eqn_conf import EqnConf
        from disNonTriSym.config.model_conf import ModelConf
        configs = [EqnConf(), ModelConf()]
        if kind in ("shell", "curves"):
            from disNonTriSym.config.data_gen_conf import DataGenConf
            configs.append(DataGenConf())
        else:
            from disNonTriSym.config.data_conf import DataConf
            from disNonTriSym.config.trainTest_conf import TrainTestConf
            configs.extend([DataConf(), TrainTestConf()])
    for conf in configs:
        manager.addConfig(conf)
    previous = sys.argv
    try:
        sys.argv = ["config_query", "--mainDir", str(root), "--config", str(config)]
        return manager.prepInpArgs()
    finally:
        sys.argv = previous


def path(root, *parts):
    """@brief Resolve configured path components relative to the release root.
    @param root Release project root.
    @param parts Non-empty configured path components.
    @return Canonical ``Path`` produced with ``os.path.join`` followed by
            ``resolve()``.
    @throws ValueError If any configured path component is missing/empty.
    @details
    ``os.path.join`` semantics are used deliberately because an absolute later
    component overrides preceding components exactly as in the existing
    application path construction.  This function resolves paths; it does not
    enforce an output category.  Use ``output_path()`` for products that must be
    contained inside a release artifact directory.
    """
    if any(not isinstance(p, str) or not p for p in parts):
        raise ValueError(f"Missing configured path component: {parts}")
    return Path(os.path.join(str(root), *parts)).resolve()


def output_path(root, category, *parts):
    """@brief Resolve an output path and enforce release-directory containment.
    @param root Release project root.
    @param category Required top-level artifact category such as ``datasets``,
                    ``checkpoints``, ``figures``, or ``output``.
    @param parts Configured path components resolved by ``path()``.
    @return Resolved output ``Path`` strictly below ``root/category``.
    @throws ValueError If the configured product escapes its assigned release
                       directory or resolves to the directory itself.
    @details
    This guard prevents alternate YAML files from accidentally writing release
    products through ``..`` or absolute paths into unrelated locations while
    still allowing the scientific code to retain its original path semantics.
    """
    result = path(root, *parts)
    directory = root / category
    if not result.is_relative_to(directory) or result == directory:
        raise ValueError(f"Configured output must be within {directory}: {result}")
    return result


def require_file(filename):
    """@brief Require a configured upstream path to be an existing regular file.
    @param filename Path required by the selected task.
    @throws FileNotFoundError If ``filename`` is absent or is not a regular file.
    @details Used for datasets, checkpoint components, and visualization inputs
             so failures occur before the expensive scientific application starts.
    """
    if not filename.is_file():
        raise FileNotFoundError(f"Required upstream file is absent: {filename}")


def unused(filename):
    """@brief Enforce the release bundle's conservative no-overwrite policy.
    @param filename Intended output path or canonical checkpoint destination.
    @throws FileExistsError If any filesystem entry already occupies the path,
                            including a dangling symbolic link.
    @details
    ``os.path.lexists`` is intentional: a dangling symlink is still a collision
    and must not be silently replaced.  Users explicitly move/remove products
    when they intend a fresh rerun.
    """
    if os.path.lexists(filename):
        raise FileExistsError(f"Refusing to overwrite configured artifact: {filename}")


def sequential_archive(directory):
    """@brief Validate the structural completeness of a sequential archive.
    @param directory Locally generated or trusted sequential checkpoint directory.
    @return Positive generator count recorded by ``sequential_best.pth``.
    @throws ValueError If the marker format/count is malformed or if the saved
                       model's generator indices disagree with that count.
    @details
    Validation is structural and configuration-independent.  The function:

    - requires ``model.pth`` and ``sequential_best.pth``;
    - requires marker format ``symgen-sequential-best-v1``;
    - reads ``numGens`` from the archive itself rather than imposing the
      Nature Communications value 11;
    - requires RNG/optimizer/trainer/bookkeeping snapshots for every saved
      generator index ``1..numGens``; and
    - requires the cumulative model state to contain exactly zero-based
      generator indices ``0..numGens-1``.

    All checkpoint loads are CPU/``weights_only`` inspections.  No model object
    is constructed or evaluated.
    """
    require_file(directory / "sequential_best.pth")
    require_file(directory / "model.pth")
    marker = torch.load(directory / "sequential_best.pth", map_location="cpu", weights_only=True)
    if (not isinstance(marker, dict) or marker.get("format") != "symgen-sequential-best-v1"
            or type(marker.get("numGens")) is not int or marker["numGens"] < 1):
        raise ValueError(f"Invalid sequential checkpoint marker: {directory}")
    count = marker["numGens"]
    for index in range(1, count + 1):
        for component in ("rng", "optimizer", "trainer", "bk"):
            require_file(directory / f"{component}_gen#{index}.pth")
    indices = model_indices(directory)
    if indices != set(range(count)):
        raise ValueError(f"Model indices disagree with saved marker: {directory}")
    return count


def model_indices(directory):
    """@brief Extract saved generator indices directly from ``model.pth`` keys.
    @param directory Checkpoint directory containing ``model.pth``.
    @return Set of integer indices appearing in ``_generators.<index>.*`` state
            keys.
    @throws ValueError For an empty/malformed state dictionary or a matched
                       generator state entry whose value is not a tensor.
    @details
    This is intentionally a lightweight checkpoint-coverage query.  It avoids
    constructing ``Generators``/``SymmetryGenerator`` objects and therefore does
    not execute scientific model logic merely to answer prerequisite questions.
    """
    require_file(directory / "model.pth")
    state = torch.load(directory / "model.pth", map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Empty or malformed model state: {directory}")
    indices = set()
    for key, value in state.items():
        match = re.match(r"^_generators\.(\d+)\.", key)
        if match:
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"Non-tensor generator state: {directory}: {key}")
            indices.add(int(match[1]))
    return indices


def require_model(directory, indices=None):
    """@brief Validate a model checkpoint and optional configured generator coverage.
    @param directory Checkpoint directory selected by the resolved YAML.
    @param indices Optional iterable of zero-based generator indices required by
                   the selected task/configuration.
    @throws FileNotFoundError If ``model.pth`` is absent.
    @throws ValueError If a sequential archive is malformed or requested indices
                       are not represented in the saved model state.
    @details
    If a sequential marker is present the whole archive is validated through
    ``sequential_archive()``.  The helper never invents a required generator
    count; it checks only the indices/count implied by the selected configuration
    or by the archive itself.
    """
    require_file(directory / "model.pth")
    if (directory / "sequential_best.pth").exists():
        sequential_archive(directory)
    if indices is not None:
        missing = set(indices) - model_indices(directory)
        if missing:
            raise ValueError(f"Configured generator indices absent from {directory}: {sorted(missing)}")


def custom_archive(directory):
    """@brief Validate the conventional custom-generator checkpoint signature.
    @param directory Custom-generator checkpoint directory.
    @throws FileNotFoundError If any of ``model.pth``, ``rng.pth``,
                              ``optimizer.pth``, ``trainer.pth``, or ``bk.pth``
                              is absent.
    @details This is a structural completeness check only; checkpoint contents
             are not modified and the fitted vector field is not evaluated.
    """
    for name in ("model", "rng", "optimizer", "trainer", "bk"):
        require_file(directory / f"{name}.pth")


def child_directories(base):
    """@brief Snapshot immediate real child-directory names of a checkpoint root.
    @param base Existing checkpoint base directory.
    @return Sorted list of immediate child directory basenames; symbolic links
            are excluded.
    @details
    Producer preflight stores this snapshot in the JSON plan.  ``finish()`` then
    subtracts it from the post-run snapshot to identify directories created by
    exactly that invocation, avoiding assumptions about trainer-generated names.
    """
    return sorted(p.name for p in base.iterdir() if p.is_dir() and not p.is_symlink())


def selected_indices(args, explicit=None):
    """@brief Derive the generator indices required by the selected configuration.
    @param args Resolved application configuration namespace.
    @param explicit Optional explicit generator-index list (for example a
                    recovered-curve selection).
    @return ``explicit`` when provided/non-empty; otherwise ``range`` derived
            from configured ``model_savedNumGens``.
    @details
    The function deliberately contains no benchmark constant.  For the default
    manuscript YAML the configured count may be 11; an alternate DE/configuration
    can request a different count without changing this helper.
    """
    if explicit:
        return explicit
    return list(range(int(args.model_savedNumGens)))


def prepare(kind, root, config):
    """@brief Build a configuration-driven preflight plan for one release task.
    @param kind Generic task category: ``shell``, ``curves``, ``discovery``,
                ``custom``, ``viz``, or ``test``.
    @param root Absolute release project root.
    @param config Selected YAML configuration path.
    @return JSON-compatible plan containing the scientific module name, resolved
            expected outputs, skip flag, and (for checkpoint producers) the
            checkpoint-root snapshot/canonical destination needed by ``finish``.
    @throws OSError For missing prerequisites or existing products.
    @throws ValueError For incompatible modes, unsafe paths, ambiguous product
                       assignments, or configuration/checkpoint mismatches.
    @note Creates only required output parent directories; it never runs a
          scientific workflow or edits configuration/checkpoint contents.
    @details
    Each branch mirrors only the *orchestration contract* of its application:

    - ``shell`` derives the complete equation-shell output set and implements
      the all-present skip / partial-present failure policy;
    - ``discovery`` and ``custom`` validate configured datasets/runtime outputs,
      checkpoint prerequisites, canonical-name collisions, and capture a
      pre-run checkpoint-directory snapshot;
    - ``curves`` validates whichever discovered/custom checkpoints are actually
      selected by YAML and protects the configured curve products;
    - ``viz`` validates configured NPY inputs and predicts the actual figure
      products, reusing the application's recovered-generator identity resolver;
    - ``test`` validates configured datasets/model and protects JSON/log/result
      outputs.

    Scientific identity remains in YAML.  This function does not check for a
    particular equation, domain, analytical generator, or hard-coded number of
    recovered generators.
    """
    args = resolved_config(kind, root, config)
    outputs = []
    plan = {"kind": kind, "module": MODULES[kind], "skip": False, "root": str(root)}
    ## Training/testing family: resolve dataset prerequisites and application
    ## runtime outputs.  Discovery/custom producers additionally record enough
    ## checkpoint-root state to canonicalize the directory after a successful run.
    if kind in ("discovery", "custom", "test"):
        if kind in ("discovery", "custom"):
            expected_mode = "symGenTrain" if kind == "discovery" else "custSymGenTrain"
            if args.trainTest_trainMode != expected_mode:
                raise ValueError(f"Selected wrapper requires trainTest_trainMode: {expected_mode}")
        require_file(path(root, args.data_sampleFolder, args.data_fileName))
        if args.data_validFileName:
            require_file(path(root, args.data_sampleFolder, args.data_validFileName))
        outputs.extend([
            output_path(root, "output", args.trainTest_saveDir, args.trainTest_configFile),
            output_path(root, "output", args.trainTest_saveDir, args.trainTest_logFile),
        ])
        if kind == "test":
            outputs.append(output_path(root, "checkpoints", args.trainTest_saveDir, args.trainTest_bkFile))
        restore = args.trainTest_checkPntRestore
        if restore:
            indices = selected_indices(args)
            require_model(path(root, args.trainTest_checkPntDir, restore), indices)
        elif kind in ("custom", "test"):
            raise ValueError("Selected application requires trainTest_checkPntRestore.")
        if kind == "custom" and args.trainTest_custSymGen_checkPntRestore:
            require_model(path(root, args.trainTest_checkPntDir, args.trainTest_custSymGen_checkPntRestore))
        if kind in ("discovery", "custom"):
            canonical = root / "checkpoints" / (
                "discovered_generators" if kind == "discovery" else "custom_generator_approximation")
            unused(canonical)
            base = output_path(root, "checkpoints", args.trainTest_checkPntDir, ".release-path-probe").parent
            base.mkdir(parents=True, exist_ok=True)
            before = child_directories(base)
            prefix = args.model_prefix
            if kind == "custom":
                # Naming sanitizer is orchestration-related; use the actual trainer utility.
                from disNonTriSym.trainTest.cust_symGen_trainer import CustSymGenTrainer
                prefix = CustSymGenTrainer._sanitizeName(prefix)
                target = CustSymGenTrainer._sanitizeName(args.model_custSymGen_vecFieldName)
                unused(base / f"{prefix}_{target}")
            else:
                if Path(prefix).name != prefix:
                    raise ValueError("Discovery model_prefix must be a single directory basename.")
                collisions = [p.name for p in base.iterdir()
                              if p.name.startswith(prefix + "_") or p.name.startswith("interm_" + prefix + "_")]
                if collisions:
                    raise FileExistsError(f"Existing native checkpoint names could collide: {collisions}")
            plan.update(base=str(base), before=before, canonical=str(canonical))
    ## Equation-shell generation is the one intentionally idempotent task: an
    ## already complete configured dataset set is accepted and skipped, whereas a
    ## partial set is rejected to avoid mixing old and newly sampled data.
    elif kind == "shell":
        if args.datagen_generationMode != "equationShell":
            raise ValueError("This wrapper requires the equationShell generation mode.")
        outputs.append(output_path(root, "datasets", args.datagen_sampleDir, args.datagen_file))
        if args.datagen_dsRatio > 0:
            # Exact split-prefix semantics from data_gen.main; not pathlib.stem.
            prefix = args.datagen_file.split(".")[0]
            outputs.extend(output_path(root, "datasets", args.datagen_sampleDir, prefix + suffix)
                           for suffix in ("_train.npy", "_valid.npy"))
        present = [os.path.lexists(p) for p in outputs]
        if all(present) and all(p.is_file() for p in outputs):
            print("Configured equation-shell dataset set already exists; skipping generation.", file=sys.stderr)
            plan["skip"] = True
        elif any(present):
            raise FileExistsError("Partial or invalid configured shell dataset set; refusing regeneration: "
                                  + ", ".join(str(p) for p in outputs))
    ## Vector-field curve generation: checkpoint prerequisites are inferred from
    ## the selected YAML.  Analytical known-generator configs naturally require no
    ## recovered checkpoint when their restore fields are empty.
    elif kind == "curves":
        if args.datagen_generationMode != "vecField" or not args.datagen_vecField_genIntegCurves:
            raise ValueError("Curve wrapper requires vecField mode with integral curves enabled.")
        restore = args.datagen_checkPntRestore
        custom = args.datagen_custSymGen_checkPntRestore
        if restore:
            indices = selected_indices(args, args.datagen_checkPntGenList if not custom else None)
            require_model(path(root, args.datagen_checkPntDir, restore), indices)
        if custom:
            if not restore:
                raise ValueError("Custom reconstruction requires the configured discovered checkpoint.")
            require_model(path(root, args.datagen_checkPntDir, custom))
        outputs.append(output_path(root, "datasets", args.datagen_sampleDir, args.datagen_vecField_integCurveFile))
        if not args.datagen_isSkipVecFiGen:
            outputs.append(output_path(root, "datasets", args.datagen_sampleDir, args.datagen_file))
            if args.datagen_dsRatio > 0:
                prefix = args.datagen_file.split(".")[0]
                outputs.extend(output_path(root, "datasets", args.datagen_sampleDir, prefix + suffix)
                               for suffix in ("_train.npy", "_valid.npy"))
    ## Visualization: protect the exact products the current plotting code will
    ## write.  Recovered-generator plots may expand one configured base filename
    ## into multiple ``_vecFi#N`` PDFs, so those paths are resolved before launch.
    elif kind == "viz":
        figure = output_path(root, "figures", args.viz_figuresDir, args.viz_integCurve_file)
        if args.viz_mode == "integralCurves":
            dataset = path(root, args.viz_sampleDir, args.viz_integCurve_dataset)
            require_file(dataset)
            # The existing plotting entry point splits the entire path on a dot.
            if str(figure).count(".") != 1:
                raise ValueError("Recovered plotting requires a dot-free project/directory path and one figure extension.")
            curves = np.load(dataset, mmap_mode="r", allow_pickle=False)
            count = curves.shape[0]
            from disNonTriSym.scripts.viz_data import _resolveGeneratorIndices
            indices = _resolveGeneratorIndices(args, count)
            stem, extension = str(figure).split(".")
            outputs.extend(Path(f"{stem}_vecFi#{i + 1}.{extension}") for i in indices)
            unused(figure)
        elif args.viz_mode == "custSymGenApprox":
            require_file(path(root, args.viz_sampleDir, args.viz_custSymGen_targetDataset))
            require_file(path(root, args.viz_sampleDir, args.viz_custSymGen_approxDataset))
            outputs.append(figure)
        else:
            raise ValueError(f"Unsupported visualization mode for these wrappers: {args.viz_mode}")
    if not plan["skip"]:
        if len(set(outputs)) != len(outputs):
            raise ValueError("Configuration assigns multiple products the same path.")
        for filename in outputs:
            unused(filename)
        for filename in outputs:
            filename.parent.mkdir(parents=True, exist_ok=True)
    plan["outputs"] = [str(p) for p in outputs]
    return plan


def finish(plan):
    """@brief Postflight a successful task and normalize producer checkpoint names.
    @param plan Unmodified JSON plan returned by ``prepare()`` for this same
                invocation and passed back through stdin by ``common.sh``.
    @throws FileNotFoundError If any configured output expected from the completed
                              task is absent.
    @throws ValueError If a producer created zero/multiple plausible checkpoint
                       directories or the selected archive fails structural checks.
    @throws FileExistsError If the canonical destination became occupied.
    @details
    All planned products are first required to exist.  Non-producer tasks then
    return immediately.  For ``discovery``/``custom``, the function compares the
    current checkpoint-root children with the snapshot captured before execution,
    selects exactly one newly created directory carrying the appropriate format
    signature, validates that archive, and renames the directory to the stable
    release name recorded in the plan.

    The operation is a directory rename only: no ``.pth`` contents are edited,
    no YAML is rewritten, no symlink is created, and no existing product is
    removed or merged.
    """
    for filename in plan["outputs"]:
        require_file(Path(filename))
    if plan["kind"] not in ("discovery", "custom"):
        return
    base = Path(plan["base"])
    new = set(child_directories(base)) - set(plan["before"])
    signature = "sequential_best.pth" if plan["kind"] == "discovery" else "model.pth"
    candidates = [base / name for name in sorted(new) if (base / name / signature).is_file()]
    if len(candidates) != 1:
        raise ValueError(f"Expected one new completed checkpoint candidate; found {candidates}; new directories: {sorted(new)}")
    candidate = candidates[0]
    if plan["kind"] == "discovery":
        sequential_archive(candidate)
    else:
        custom_archive(candidate)
    canonical = Path(plan["canonical"])
    unused(canonical)
    candidate.rename(canonical)
    print(f"Completed checkpoint normalized: {candidate} -> {canonical}")


def main():
    """@brief Command-line interface used internally by ``common.sh``.
    @details
    Supported subcommands are:

    - ``prepare KIND ROOT CONFIG``: resolve/validate the selected task and print
      its JSON execution plan;
    - ``field {module,skip}``: read a JSON plan from stdin and print one field
      for simple Bash consumption; and
    - ``finish``: read the original JSON plan from stdin and perform postflight
      output/checkpoint verification.

    Expected filesystem/configuration errors are converted into one concise
    ``Release prerequisite/collision check failed`` message and a nonzero exit.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("kind", choices=MODULES)
    prep.add_argument("root", type=Path)
    prep.add_argument("config", type=Path)
    sub.add_parser("finish")
    field = sub.add_parser("field")
    field.add_argument("name", choices=("module", "skip"))
    options = parser.parse_args()
    try:
        if options.command == "prepare":
            require_file(options.config)
            print(json.dumps(prepare(options.kind, options.root.resolve(), options.config)))
        elif options.command == "finish":
            finish(json.load(sys.stdin))
        else:
            value = json.load(sys.stdin)[options.name]
            print(str(value).lower() if isinstance(value, bool) else value)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Release prerequisite/collision check failed: {error}\n")


if __name__ == "__main__":
    main()
