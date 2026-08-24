"""Settings shared by training and prediction."""
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_device(name="auto"):
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available. Use --device cpu or --device auto.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is not available. Use --device cpu or --device auto.")
    return torch.device(name)


def audio_directory(data_dir, split):
    """Accept both train_audio/ and Kaggle's train_audio/train_audio/ layout."""
    folder = Path(data_dir) / f"{split}_audio"
    nested = folder / f"{split}_audio"
    if nested.is_dir():
        return nested
    if folder.is_dir():
        return folder
    raise FileNotFoundError(f"Audio folder not found: {folder}")
