"""Create predictions with: python -m src.predict --help"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.common import get_device
from src.dataset import DigitAudioDataset, validate_manifest
from src.model import get_resnet18_model


def predict(args):
    if args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("Use a positive batch size and nonnegative workers.")
    device = get_device(args.device)
    folder = Path(args.audio_dir)
    output = Path(args.output)
    if output.exists():
        raise ValueError("The output file already exists. Choose another --output path.")
    if args.csv:
        # Ignore placeholder labels in sample_submission.csv; preserve its row order.
        frame = pd.read_csv(args.csv, dtype={"id": str})
        if "id" not in frame:
            raise ValueError("The prediction CSV must contain an id column.")
        frame = frame[["id"]]
    else:
        frame = pd.DataFrame({"id": sorted(path.stem for path in folder.glob("*.wav"))})
    validate_manifest(frame)
    missing = [item for item in frame["id"] if not (folder / f"{item}.wav").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} test WAV files; first missing ID: {missing[0]}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "model_state_dict" in checkpoint:
        weights = checkpoint["model_state_dict"]
        features = checkpoint["config"]["features"]
    else:
        # Original notebook checkpoints contain only model weights.
        weights = checkpoint
        features = {"sample_rate": 16000, "max_length": 16000, "n_mels": 64}
    dataset = DigitAudioDataset(frame, folder, **features, is_train=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    model = get_resnet18_model(device=device)
    model.load_state_dict(weights)
    model.eval()
    ids, labels = [], []
    with torch.inference_mode():
        for inputs, batch_ids in tqdm(loader, desc="Predict"):
            labels.extend(model(inputs.to(device)).argmax(1).cpu().tolist())
            ids.extend(batch_ids)
    result = pd.DataFrame({"id": ids, "label": labels})
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Saved {len(result)} predictions to {output}")
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--audio-dir", required=True, help="Folder directly containing test WAV files")
    p.add_argument("--csv", help="Optional CSV with IDs in the required output order")
    p.add_argument("--output", default="submission.csv")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return p


if __name__ == "__main__":
    p = parser()
    try:
        predict(p.parse_args())
    except (ValueError, FileNotFoundError) as exc:
        p.exit(2, f"Error: {exc}\n")
