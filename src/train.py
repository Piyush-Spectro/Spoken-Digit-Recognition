"""Train with: python -m src.train --data-dir /path/to/data"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.common import audio_directory, get_device, seed_everything
from src.dataset import DigitAudioDataset, validate_manifest
from src.model import get_resnet18_model


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, labels in tqdm(loader, desc="Train" if training else "Validation", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
    if count == 0:
        raise ValueError("The data loader is empty.")
    return loss_sum / count, correct / count


def train(args):
    if args.epochs < 1 or args.batch_size < 2 or args.num_workers < 0:
        raise ValueError("Use at least one epoch, a batch size of at least two and nonnegative workers.")
    if not 0 < args.val_size < 1 or args.learning_rate <= 0:
        raise ValueError("Validation fraction must be between 0 and 1; learning rate must be positive.")
    seed_everything(args.seed)
    device = get_device(args.device)
    data_dir, output_dir = Path(args.data_dir), Path(args.output_dir)
    frame = pd.read_csv(data_dir / "train.csv", dtype={"id": str})
    validate_manifest(frame, require_labels=True)
    frame["label"] = pd.to_numeric(frame["label"]).astype(int)
    train_data, val_data = train_test_split(
        frame, test_size=args.val_size, stratify=frame["label"], random_state=args.seed)
    folder = audio_directory(data_dir, "train")
    missing = [item for item in frame["id"] if not (folder / f"{item}.wav").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} training WAV files; first missing ID: {missing[0]}")
    feature_config = {"sample_rate": 16000, "max_length": 16000, "n_mels": 64}
    training = DigitAudioDataset(train_data, folder, **feature_config, is_train=True)
    validation = DigitAudioDataset(val_data, folder, **feature_config, is_train=False)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, generator=generator)
    val_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("The output folder is not empty. Choose a new --output-dir for this run.")
    config = {**vars(args), "data_dir": str(data_dir.resolve()), "output_dir": str(output_dir.resolve()),
              "device_used": str(device), "features": feature_config, "torch_version": str(torch.__version__)}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    pd.concat([train_data.assign(split="train"), val_data.assign(split="validation")]).to_csv(
        output_dir / "split.csv", index=False)

    model = get_resnet18_model(device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_accuracy, history = -1.0, []
    print(f"Device: {device}; training clips: {len(training)}; validation clips: {len(validation)}")
    for epoch in range(1, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                        "validation_loss": val_loss, "validation_accuracy": val_accuracy,
                        "learning_rate": learning_rate})
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        print(f"Epoch {epoch}/{args.epochs}: train accuracy {train_accuracy:.4f}, "
              f"validation accuracy {val_accuracy:.4f}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "validation_accuracy": val_accuracy, "config": config},
                       output_dir / "best_model.pt")
            print("Saved best_model.pt")
    return history


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", required=True, help="Folder containing train.csv and train_audio/")
    p.add_argument("--output-dir", default="runs/baseline")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return p


if __name__ == "__main__":
    p = parser()
    try:
        train(p.parse_args())
    except (ValueError, FileNotFoundError) as exc:
        p.exit(2, f"Error: {exc}\n")
