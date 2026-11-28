r"""Ablation of patient-specific mixture weights in SurvivalMDN on SUPPORT.

Research question:
    The SurvivalMDN predicts a Gaussian mixture whose means, scales *and*
    mixture weights all depend on the patient. The means and scales already
    carry patient-specific information. How much do patient-specific mixture
    weights add on top of that?

Hypothesis:
    Patient-specific weights give a lower test integrated Brier score (IBS)
    than a single shared weight vector. Uniform weights (1/K for everyone)
    are a reference point showing what learning any weights at all buys.

Experimental setup:
    * Data: released SUPPORT split 1 (train/valid/test), or ``--synthetic``
      random data of the same shape for a code check without the real files.
      We use the split published with the Survival-MDN paper instead of
      building one with PyHealth's ``Support2Dataset``, so the results stay
      comparable to the paper.
    * Model: ``SurvivalMDN`` with ``n_components=5``. Means and scales are
      patient-specific in every run; only ``weight_mode`` changes:
      ``uniform`` (fixed 1/K), ``shared`` (one learned vector), ``patient``
      (predicted from features, the default model behavior).
    * Grid: 3 weight modes x 2 hidden sizes ([32, 32, 32] and [64, 64, 64])
      x 3 seeds (0, 1, 2) = 18 runs.
    * Same start: with the same seed, all three modes start with identical
      hidden layers and mean and scale heads, so runs differ only in how the
      mixture weights are produced.
    * Held constant: Adam, learning rate 0.001, batch size 256, gradient
      clipping at 100, maximum epochs, patience, and early stopping on
      validation NLL with the best-epoch weights restored. The test set is
      used only for the final evaluation of each run.
    * Metrics on the test set: IBS (primary, lower is better), IPCW C-index
      and IBLL (higher is better) at censoring cutoff 1e-8, plus the same
      three metrics at cutoffs 0.2 and 0.4 as a robustness check.
    * Reported: mean and std over seeds for every (mode, hidden size) config,
      and *matched* differences (patient minus shared, patient minus uniform)
      computed within each (seed, hidden size) pair, which cancels
      seed-to-seed variation shared by the compared runs.

Results:
    SUPPORT split 1 (test: 1727 rows, 1232 events, 495 censored). IBS is
    lower-is-better. C-index and IBLL are higher-is-better. All numbers come
    from ``runs.csv``, ``summary.csv`` and ``matched_differences.csv``.

    Mean ± std over 3 seeds, test set, censoring cutoff 1e-8. Time is the
    training time in seconds and depends on how many epochs early stopping ran.

    weight_mode  hidden  IBS              C-index        IBLL
    uniform      32      0.1915 ± 0.0002  0.603 ± 0.001  -0.5642 ± 0.0004
    shared       32      0.1918 ± 0.0002  0.604 ± 0.002  -0.5649 ± 0.0008
    patient      32      0.1885 ± 0.0005  0.616 ± 0.002  -0.5561 ± 0.0016
    uniform      64      0.1910 ± 0.0008  0.608 ± 0.005  -0.5632 ± 0.0024
    shared       64      0.1911 ± 0.0008  0.608 ± 0.004  -0.5632 ± 0.0022
    patient      64      0.1889 ± 0.0010  0.621 ± 0.003  -0.5571 ± 0.0022

    weight_mode  hidden  parameters  time (s)
    uniform      32       3341       2.14 ± 0.29
    shared       32       3346       2.74 ± 0.38
    patient      32       3506       2.08 ± 0.27
    uniform      64      10765       1.60 ± 0.17
    shared       64      10770       1.61 ± 0.17
    patient      64      11090       1.32 ± 0.08

    Matched differences, mean ± std over the 3 seeds (same seed and hidden
    size). IBS below zero favors patient. C-index and IBLL above zero favor
    patient.

    comparison         hidden  IBS               C-index        IBLL
    patient - shared   32      -0.0033 ± 0.0003  0.012 ± 0.000  0.0088 ± 0.0009
    patient - shared   64      -0.0022 ± 0.0002  0.012 ± 0.003  0.0061 ± 0.0002
    patient - uniform  32      -0.0029 ± 0.0006  0.013 ± 0.003  0.0082 ± 0.0017
    patient - uniform  64      -0.0021 ± 0.0002  0.013 ± 0.004  0.0061 ± 0.0003

    Matched pairs where patient had lower IBS (6 pairs per comparison: 2 hidden
    sizes x 3 seeds):

    cutoff  patient vs shared  patient vs uniform
    1e-8    6 of 6             6 of 6
    0.2     6 of 6             6 of 6
    0.4     6 of 6             6 of 6

    Findings:
    * The hypothesis held in this experiment. Patient-specific weights gave a
      lower IBS than shared weights in all 6 matched pairs. The mean IBS gain
      was 0.0033 at hidden size 32 and 0.0022 at hidden size 64. Patient also
      had the higher C-index and IBLL in all 6 pairs against both baselines.
    * Shared weights were not better than uniform weights. Shared had the lower
      IBS in 0 of 6 pairs, and the mean IBS differed by 0.0003 or less
      (0.1918 vs 0.1915 at size 32, 0.1911 vs 0.1910 at size 64). Learning one
      global weight vector gave no gain over fixed 1/K weights.
    * Patient-specific weights cost 160 more parameters than shared weights at
      hidden size 32 (3506 vs 3346) and 320 more at size 64 (11090 vs 10770).
      That is 4.8% and 3.0% more parameters. The patient model with hidden size
      32 (IBS 0.1885) beat the shared and uniform models with hidden size 64
      (IBS 0.1911 and 0.1910), which have about 3 times as many parameters.
    * The results hold at cutoffs 0.2 and 0.4. Patient had the lower IBS in
      6 of 6 pairs for both comparisons at both cutoffs. The mean IBS gain
      against shared was 0.0036 (size 32) and 0.0025 (size 64) at both
      cutoffs. Against uniform it was 0.0032 and 0.0024 at both cutoffs.

    Limitations:
    * Only 3 seeds, so the std values are rough. No significance test was run.
    * One data split (split 1). Other splits could differ.
    * CPU, float32, one thread, deterministic mode, one set of training
      settings, and 5 mixture components.
    * The gains are small: about 0.002 to 0.003 in IBS on a base near 0.19.
      They are larger than the seed std of the IBS values (at most 0.0010),
      but they are small in absolute terms.
    * The size of the gain depends on the shared starting point. A rerun in
      which all modes started from a different shared starting point moved
      the mean gains by up to 0.0014 (0.0027 at size 32 and 0.0036 at size 64
      against shared). Patient still won all 6 pairs.
    * Only two hidden sizes were tried. The test set was used once per run,
      after the best validation epoch was restored.

    Command used to produce these results:

        python examples/survival_mdn_support_ablation.py \
            --data-dir ~/data/support --output-dir output/weight-ablation

Usage:
    python examples/survival_mdn_support_ablation.py --synthetic \
        --epochs 2 --output-dir output/weight-ablation-smoke
"""

import argparse
import hashlib
import io
import json
import logging
import os
import random
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock, Timeout

# Reuse the SUPPORT loader and metrics from the baseline script.
from survival_mdn_support import (
    INTEGRATION_STEPS,
    METRIC_CUTOFFS,
    MODEL_CONFIG,
    OFFSET,
    _environment,
    _evaluate_metrics,
    load_support_split,
)
from torch.utils.data import DataLoader

from pyhealth.datasets import SampleDataset, create_sample_dataset, get_dataloader
from pyhealth.models import SurvivalMDN
from pyhealth.trainer import Trainer

WEIGHT_MODES = ("uniform", "shared", "patient")
HIDDEN_SIZES = (32, 64)
N_LAYERS = 3
FEATURE_WIDTH = 27
# Training settings used for every run.
LEARNING_RATE = 0.001
BATCH_SIZE = 256
MAX_GRAD_NORM = 100
# Censoring cutoffs for the metrics. The first one is the main result.
CUTOFFS = METRIC_CUTOFFS
SYNTHETIC_SEED = 0
SYNTHETIC_SIZES = (400, 150, 250)
METRICS = ("ibs", "c_index", "ibll")
# Pairs of modes to compare (patient minus the other mode).
DIFFERENCES = (("patient", "shared"), ("patient", "uniform"))
# Output files. The marker is written last and holds the SHA-256 of each table.
CSV_FILES = ("runs.csv", "summary.csv", "matched_differences.csv")
MARKER_FILE = "run_complete.json"
# Locked by the OS for the whole run so only one run writes to a directory.
# The OS releases it when the process exits, so a leftover file never blocks.
LOCK_FILE = "run.lock"


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so a run is repeatable.

    Args:
        seed: Non-negative integer seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_synthetic_datasets(
    sizes: Sequence[int] = SYNTHETIC_SIZES, seed: int = SYNTHETIC_SEED
) -> dict[str, SampleDataset]:
    """Create fake SUPPORT-shaped train/valid/test datasets.

    Event times are exponential with a rate that depends on two features, and
    censoring times are independent exponentials, so both events and censored
    patients appear in every partition. The data only exercises the code; it
    is not meant to say anything about the models.

    Args:
        sizes: Number of rows in the train, valid and test partitions.
        seed: Seed of the random generator.

    Returns:
        Dictionary mapping ``"train"``, ``"valid"`` and ``"test"`` to datasets
        with the same fields as :func:`load_support_split`.
    """
    rng = np.random.default_rng(seed)
    datasets: dict[str, SampleDataset] = {}
    for phase, size in zip(("train", "valid", "test"), sizes):
        features = rng.normal(size=(size, FEATURE_WIDTH)).astype(np.float32)
        rate = np.exp(0.5 * features[:, 0] - 0.3 * features[:, 1])
        event_time = rng.exponential(1.0 / rate)
        censor_time = rng.exponential(2.0, size=size)
        released = np.minimum(event_time, censor_time)
        event = (event_time <= censor_time).astype(np.float32)
        samples = []
        for row in range(size):
            identifier = f"synthetic-{phase}-row{row:06d}"
            samples.append(
                {
                    "patient_id": identifier,
                    "record_id": identifier,
                    "source_row_index": row,
                    "partition": phase,
                    "released_duration": float(released[row]),
                    "features": features[row].tolist(),
                    "duration": float(np.float32(released[row] + OFFSET)),
                    "event": float(event[row]),
                }
            )
        train = datasets.get("train")
        datasets[phase] = create_sample_dataset(
            samples,
            {"features": "tensor"},
            {"duration": "tensor", "event": "tensor"},
            in_memory=True,
            input_processors=train.input_processors if train else None,
            output_processors=train.output_processors if train else None,
        )
    return datasets


def model_config(weight_mode: str, hidden_size: int) -> dict:
    """Build the constructor settings for one ablation model."""
    return {
        **MODEL_CONFIG,
        "hidden_dims": [hidden_size] * N_LAYERS,
        "weight_mode": weight_mode,
    }


def training_config(epochs: int, patience: int) -> dict:
    """Build the Trainer settings shared by every configuration in the sweep."""
    return {
        "epochs": epochs,
        "optimizer_class": torch.optim.Adam,
        "optimizer_params": {"lr": LEARNING_RATE},
        "weight_decay": 0,
        "max_grad_norm": MAX_GRAD_NORM,
        "monitor": "loss",
        "monitor_criterion": "min",
        "patience": patience,
        "load_best_model_at_last": True,
    }


def run_once(
    datasets: dict[str, SampleDataset],
    weight_mode: str,
    hidden_size: int,
    seed: int,
    epochs: int,
    patience: int,
) -> dict[str, float]:
    """Train one model, select it on validation NLL, evaluate it on test.

    Args:
        datasets: Train, valid and test datasets.
        weight_mode: ``"uniform"``, ``"shared"`` or ``"patient"``.
        hidden_size: Width of each of the three hidden layers.
        seed: Seed for initialization and training batch order.
        epochs: Maximum number of epochs.
        patience: Epochs without validation improvement before stopping.

    Returns:
        One result row: identifiers, parameter count, training time, best
        epoch (1-based), epochs run, and test metrics at every cutoff. Metric
        columns for the primary cutoff are unsuffixed (``ibs``); the others
        carry a ``_cut<value>`` suffix.
    """
    train, valid, test = (datasets[phase] for phase in ("train", "valid", "test"))
    set_seed(seed)
    config = model_config(weight_mode, hidden_size)
    model = SurvivalMDN(train, **config).cpu().float()
    n_params = sum(p.numel() for p in model.parameters())
    trainer = Trainer(model, device="cpu", enable_logging=False)
    valid_loader = get_dataloader(valid, batch_size=len(valid), shuffle=False)
    # Save the validation loss after each epoch so we can find the best
    # epoch. The trainer does not return it.
    validation_nll: list[float] = []
    evaluate = trainer.evaluate

    def recording_evaluate(dataloader: DataLoader) -> dict[str, float]:
        """Evaluate as the trainer does and record the validation loss.

        Args:
            dataloader: Validation data loader.

        Returns:
            Scores from the trainer's own ``evaluate``.
        """
        scores = evaluate(dataloader)
        validation_nll.append(scores["loss"])
        return scores

    trainer.evaluate = recording_evaluate
    started = time.perf_counter()
    trainer.train(
        get_dataloader(train, batch_size=BATCH_SIZE, shuffle=True, seed=seed),
        val_dataloader=valid_loader,
        **training_config(epochs, patience),
    )
    train_seconds = time.perf_counter() - started
    trainer.evaluate = evaluate
    # Use the test set only once, after loading the best model.
    _, report = _evaluate_metrics(model, test)
    row: dict[str, float] = {
        "weight_mode": weight_mode,
        "hidden_size": hidden_size,
        "seed": seed,
        "n_params": n_params,
        "train_seconds": train_seconds,
        "best_epoch": int(np.argmin(validation_nll)) + 1,
        "epochs_run": len(validation_nll),
    }
    for cutoff, result in zip(CUTOFFS, report["cutoffs"]):
        suffix = "" if cutoff == CUTOFFS[0] else f"_cut{cutoff}"
        for metric in METRICS:
            row[f"{metric}{suffix}"] = result["scores"][metric]
    return row


def metric_columns(results: pd.DataFrame) -> list[str]:
    """List the metric columns of a results table.

    Args:
        results: Per-run results from :func:`run_once`.

    Returns:
        Names of all metric columns, primary cutoff first.
    """
    return [c for c in results.columns if c.split("_cut")[0] in METRICS]


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and std across seeds for each configuration.

    Args:
        results: Per-run results.

    Returns:
        Table indexed by (weight_mode, hidden_size) with ``<column>_mean`` and
        ``<column>_std`` for metrics, parameter count, time and best epoch.
    """
    columns = metric_columns(results) + ["n_params", "train_seconds", "best_epoch"]
    grouped = results.groupby(["weight_mode", "hidden_size"])[columns]
    summary = grouped.agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    return summary


def matched_differences(results: pd.DataFrame) -> pd.DataFrame:
    """Compute patient-minus-baseline differences within matched runs.

    Runs are matched on (seed, hidden size): the same initialization seed and
    network width, differing only in weight mode. IBS differences below zero
    favor patient-specific weights; for C-index and IBLL, above zero does.

    Args:
        results: Per-run results containing the needed weight modes.

    Returns:
        Table indexed by (comparison, hidden_size) with the mean and std over
        seeds of each metric difference. Incomplete pairs are skipped.
        Comparisons whose modes are missing from ``results`` are skipped, so
        the table is empty (with the same index and columns) when no
        comparison can be made, for example in a uniform-only run.
    """
    columns = metric_columns(results)
    table_columns = ["comparison", "hidden_size", "n_pairs"] + [
        f"{column}_{stat}" for column in columns for stat in ("mean", "std")
    ]
    wide = results.set_index(["hidden_size", "seed", "weight_mode"])[columns]
    rows = []
    for left, right in DIFFERENCES:
        modes = wide.index.get_level_values("weight_mode")
        if left not in modes or right not in modes:
            continue
        diff = wide.xs(left, level="weight_mode") - wide.xs(right, level="weight_mode")
        # Drop incomplete pairs.
        diff = diff.dropna()
        for hidden_size, group in diff.groupby(level="hidden_size"):
            row = {"comparison": f"{left} - {right}", "hidden_size": hidden_size}
            row["n_pairs"] = len(group)
            for column in columns:
                row[f"{column}_mean"] = group[column].mean()
                row[f"{column}_std"] = group[column].std()
            rows.append(row)
    table = pd.DataFrame(rows, columns=table_columns)
    return table.set_index(["comparison", "hidden_size"])


def format_table(table: pd.DataFrame, columns: Sequence[str]) -> str:
    """Render the chosen columns of a summary table as aligned text.

    Args:
        table: Table from :func:`summarize` or :func:`matched_differences`.
        columns: Column names (without ``_mean``/``_std``) to show as
            ``mean ± std``.

    Returns:
        Multi-line string.
    """
    shown = pd.DataFrame(index=table.index)
    for column in columns:
        shown[column] = [
            f"{mean:.4f} ± {std:.4f}"
            for mean, std in zip(table[f"{column}_mean"], table[f"{column}_std"])
        ]
    return shown.to_string()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file.

    Args:
        path: File to hash.

    Returns:
        Hex digest of the file's bytes.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_marker(
    output_dir: Path, arguments: dict, configuration: dict | None = None
) -> None:
    """Write ``run_complete.json`` with the hash of each result table.

    Call it only after all three tables are written.

    Args:
        output_dir: Directory that holds the tables.
        arguments: Command line arguments of the run.
        configuration: Effective settings and input provenance for this sweep.
    """
    hashes = {}
    for name in CSV_FILES:
        hashes[name] = file_sha256(output_dir / name)
    marker = {"arguments": arguments, "sha256": hashes}
    if configuration is not None:
        marker["configuration"] = configuration
    text = json.dumps(marker, indent=2, default=str)
    # Write a temp file and swap it in, so a stopped run never leaves half a marker.
    temporary = output_dir / f"{MARKER_FILE}.tmp"
    temporary.write_text(text + "\n")
    os.replace(temporary, output_dir / MARKER_FILE)


def load_complete_run(output_dir: Path) -> dict | None:
    """Load the tables of one completed run.

    Each file is read once. The tables are parsed from the same bytes whose
    hash was checked, so a run that rewrites the directory meanwhile cannot
    mix its files into the result.

    Args:
        output_dir: Directory written by :func:`main`.

    Returns:
        ``None`` unless ``run_complete.json`` is valid and every table matches
        the hash stored in it. Otherwise a dict mapping each CSV file name to
        its table, plus ``"arguments"`` with the arguments of the run.
    """
    try:
        marker = json.loads((output_dir / MARKER_FILE).read_text())
        contents = {name: (output_dir / name).read_bytes() for name in CSV_FILES}
    except (OSError, ValueError):
        return None
    hashes = marker.get("sha256") if isinstance(marker, dict) else None
    if not isinstance(hashes, dict):
        return None
    for name, data in contents.items():
        if hashlib.sha256(data).hexdigest() != hashes.get(name):
            return None
    tables = {name: pd.read_csv(io.BytesIO(data)) for name, data in contents.items()}
    return {**tables, "arguments": marker.get("arguments", {})}


def is_complete_run(output_dir: Path) -> bool:
    """Check that the tables in a directory come from one completed run.

    Args:
        output_dir: Directory written by :func:`main`.

    Returns:
        True if ``run_complete.json`` exists and every table matches the
        hash stored in it.
    """
    return load_complete_run(output_dir) is not None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate command line arguments, then reserve the output dir.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Parsed arguments. ``args.lock`` is a held lock on ``--output-dir``;
        the caller releases it when the run ends.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path, help="Released SUPPORT files")
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="Use small fake data of the same shape instead of --data-dir",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--weight-modes", nargs="+", choices=WEIGHT_MODES, default=WEIGHT_MODES
    )
    parser.add_argument(
        "--hidden-sizes",
        type=int,
        nargs="+",
        default=HIDDEN_SIZES,
        help="Width of each of the three hidden layers",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete old results in --output-dir before running. A directory "
            "in use by another run is still refused."
        ),
    )
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.patience < 1:
        parser.error("epochs and patience must be positive")
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("seeds must be in [0, 2**32)")
    if any(h < 1 for h in args.hidden_sizes):
        parser.error("hidden sizes must be positive")
    # Each configuration must run only once.
    for option, values in (
        ("--seeds", args.seeds),
        ("--hidden-sizes", args.hidden_sizes),
        ("--weight-modes", args.weight_modes),
    ):
        if len(set(values)) != len(values):
            parser.error(f"{option} has duplicate values: {' '.join(map(str, values))}")
    # Check the data before touching the output dir, so --overwrite never
    # deletes results for a run that cannot start.
    if not args.synthetic:
        missing = [
            name
            for name in ("train_1.npz", "valid_1.npz", "test_1.npz")
            if not (args.data_dir / name).is_file()
        ]
        if missing:
            parser.error(f"--data-dir {args.data_dir} is missing {', '.join(missing)}")
    # Take the lock before looking at the results in the directory.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.lock = FileLock(args.output_dir / LOCK_FILE)
    try:
        args.lock.acquire(timeout=0)
    except Timeout:
        parser.error(
            f"{args.output_dir} is in use by another run (it holds {LOCK_FILE}). "
            "Wait for that run to finish, or use a new --output-dir."
        )
    existing = [
        name for name in (*CSV_FILES, MARKER_FILE) if (args.output_dir / name).exists()
    ]
    if existing and not args.overwrite:
        args.lock.release()
        parser.error(
            f"{args.output_dir} already has {', '.join(existing)}. "
            "Use a new --output-dir, or pass --overwrite to delete them first."
        )
    return args


def main(argv: Sequence[str] | None = None) -> pd.DataFrame:
    """Run the weight-mode ablation and write results to ``--output-dir``.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Per-run results table, also saved as ``runs.csv``.
    """
    args = parse_args(argv)
    lock = args.lock
    del args.lock  # Keep it out of the arguments saved in the marker.
    try:
        return _run(args)
    finally:
        lock.release()


def _run(args: argparse.Namespace) -> pd.DataFrame:
    """Run every configuration and write the tables and the marker.

    Args:
        args: Arguments from :func:`parse_args`, with the output dir locked.

    Returns:
        Per-run results table.
    """
    # Same settings as the baseline script, so results are repeatable.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    logging.getLogger("pyhealth.trainer").setLevel(logging.WARNING)
    if args.synthetic:
        datasets = make_synthetic_datasets(seed=SYNTHETIC_SEED)
        data = {
            "source": "synthetic",
            "generator_seed": SYNTHETIC_SEED,
            "partition_sizes": {name: len(part) for name, part in datasets.items()},
            "duration_offset": OFFSET,
        }
    else:
        loaded = load_support_split(args.data_dir, split=1)
        datasets = loaded["datasets"]
        data = {"source": "released SUPPORT", **loaded["metadata"]}
    training = training_config(args.epochs, args.patience)
    training["optimizer_class"] = training["optimizer_class"].__name__
    configuration = {
        "data": data,
        "models": [
            model_config(mode, width)
            for mode in args.weight_modes
            for width in args.hidden_sizes
        ],
        "training": {
            **training,
            "batch_size": BATCH_SIZE,
            "device": "cpu",
            "dtype": "float32",
        },
        "evaluation": {
            "metrics": METRICS,
            "censoring_cutoffs": CUTOFFS,
            "integration_steps": INTEGRATION_STEPS,
        },
        "environment": _environment(),
    }
    if args.overwrite:
        # Only now that the data loaded. Marker first, so a stopped rerun
        # never looks complete.
        for name in (MARKER_FILE, *CSV_FILES):
            (args.output_dir / name).unlink(missing_ok=True)
    configs = [
        (mode, size, seed)
        for size in args.hidden_sizes
        for seed in args.seeds
        for mode in args.weight_modes
    ]
    rows = []
    for number, (mode, size, seed) in enumerate(configs, start=1):
        row = run_once(datasets, mode, size, seed, args.epochs, args.patience)
        rows.append(row)
        print(
            f"[{number}/{len(configs)}] {mode:8s} hidden={size:3d} seed={seed} "
            f"IBS={row['ibs']:.4f} C={row['c_index']:.4f} IBLL={row['ibll']:.4f} "
            f"best_epoch={row['best_epoch']} time={row['train_seconds']:.1f}s"
        )
        # Save after each run so results are kept if the job stops.
        pd.DataFrame(rows).to_csv(args.output_dir / "runs.csv", index=False)
    results = pd.DataFrame(rows)
    summary = summarize(results)
    summary.to_csv(args.output_dir / "summary.csv")
    print("\nMean ± std across seeds (test set, cutoff 1e-8):")
    print(format_table(summary, [*METRICS, "n_params", "best_epoch"]))
    differences = matched_differences(results)
    # Always write it, so a rerun never leaves an older file behind.
    differences.to_csv(args.output_dir / "matched_differences.csv")
    write_marker(args.output_dir, vars(args), configuration)
    if len(differences):
        print("\nMatched differences (same seed and hidden size):")
        print("IBS < 0 favors the first mode; C-index and IBLL > 0 do.")
        print(format_table(differences, METRICS))
    else:
        print("\nNo matched differences: the runs need patient and shared or uniform.")
    print(f"\nResults written to {args.output_dir.resolve()}")
    return results


if __name__ == "__main__":
    main()
