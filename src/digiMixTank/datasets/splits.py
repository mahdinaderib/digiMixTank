"""Choose which sample files are used for training and for validation.

Two modes, set by ``data.val_size``:

* ``val_size: 0`` (default): train on every file in ``train_dir`` and monitor
  ``eval_dir`` during training.
* ``val_size: N``: hold out N files of ``train_dir`` as a validation set for
  hyperparameter selection. No sample in ``eval_dir`` is loaded.

The held-out files depend only on the file names and ``data.split_seed``. They
do not depend on ``data.seed`` or ``model.seed``, so every configuration and
every initialization seed is compared on the same validation set.
"""
import json
from pathlib import Path

import numpy as np


def split_train_val(files, val_size, split_seed):
    """Return (train_files, val_files), both sorted by file name."""
    files = sorted(files, key=lambda p: Path(p).name)
    if not 0 < val_size < len(files):
        raise ValueError(
            f"val_size must be between 1 and {len(files) - 1}; "
            f"got {val_size} for {len(files)} files."
        )
    permutation = np.random.default_rng(split_seed).permutation(len(files))
    val_indices = set(permutation[:val_size].tolist())
    train_files = [f for i, f in enumerate(files) if i not in val_indices]
    val_files = [f for i, f in enumerate(files) if i in val_indices]
    return train_files, val_files


def resolve_splits(config):
    """Return (train_files, val_files) for this config."""
    train_files = sorted(Path(config.data.train_dir).glob("*.pt"))
    val_size = int(config.data.get("val_size", 0))
    if val_size == 0:
        return train_files, sorted(Path(config.data.eval_dir).glob("*.pt"))

    # Only the file names of eval_dir are read here, to catch a train_dir that
    # contains test samples.
    test_names = {p.name for p in Path(config.data.eval_dir).glob("*.pt")}
    leaked = sorted(test_names & {p.name for p in train_files})
    if leaked:
        raise ValueError(
            f"{len(leaked)} files appear in both train_dir and eval_dir, "
            f"e.g. {leaked[:3]}."
        )
    return split_train_val(train_files, val_size, int(config.data.get("split_seed", 0)))


def save_split(path, config, train_files, val_files):
    """Record exactly which files were used for training and validation."""
    with open(path, "w") as file:
        json.dump(
            {
                "val_size": int(config.data.get("val_size", 0)),
                "split_seed": int(config.data.get("split_seed", 0)),
                "train": [Path(f).name for f in train_files],
                "val": [Path(f).name for f in val_files],
            },
            file,
            indent=1,
        )
