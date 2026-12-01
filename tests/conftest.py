"""Shared fixtures: a tiny in-memory data set with the HAM10000 columns (no files, no downloads)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import CLASSES, Config          # noqa: E402
from data import make_folds, fold_splits    # noqa: E402

LESIONS_PER_CLASS = {"akiec": 10, "bcc": 12, "bkl": 14, "df": 10, "mel": 16, "nv": 40, "vasc": 10}


@pytest.fixture
def tiny(tmp_path):
    """(images, meta, cfg, folds, splits of fold 0): 7 unbalanced classes, 2 images per lesion, 32 x 32 px."""
    rng = np.random.default_rng(0)
    rows = []
    for ci, (dx, n) in enumerate(LESIONS_PER_CLASS.items()):
        for li in range(n):
            for _ in range(2):
                rows.append(dict(lesion_id=f"L{ci}_{li:03d}", image_id=f"I{len(rows):05d}", dx=dx,
                                 label=CLASSES.index(dx)))
    meta = pd.DataFrame(rows)
    images = rng.integers(0, 255, size=(len(meta), 32, 32, 3), dtype=np.uint8)
    for i, lab in enumerate(meta.label):                     # a class signal, so training can move
        images[i, :, :, lab % 3] //= (lab + 2)
    cfg = Config()
    cfg.device, cfg.amp, cfg.num_workers, cfg.batch_size = "cpu", False, 0, 16
    cfg.max_epochs, cfg.patience, cfg.crt_epochs, cfg.image_size = 1, 1, 2, 32
    cfg.out_dir = str(tmp_path)
    folds = make_folds(meta, cfg.n_folds, cfg.seed)
    splits = fold_splits(meta, folds, 0, cfg)
    return images, meta, cfg, folds, splits
