"""Load WAV files and convert them to log-mel spectrograms."""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.transforms as T
from torch.utils.data import Dataset


def validate_manifest(frame, require_labels=False):
    if frame.empty or "id" not in frame:
        raise ValueError("The CSV must contain an id column and at least one row.")
    if frame["id"].isna().any() or frame["id"].duplicated().any():
        raise ValueError("Audio IDs must be present and unique.")
    for item in frame["id"]:
        if not isinstance(item, str) or not item.strip() or any(c in item for c in "/\\") or item in {".", ".."}:
            raise ValueError("Each id must be a filename stem, without a folder or .wav extension.")
        if item.lower().endswith(".wav"):
            raise ValueError("Use audio IDs without the .wav extension.")
    if require_labels and "label" not in frame:
        raise ValueError("Training data must contain a label column.")
    if "label" in frame:
        labels = pd.to_numeric(frame["label"], errors="coerce")
        if labels.isna().any() or not labels.between(0, 9).all() or not (labels % 1 == 0).all():
            raise ValueError("Labels must be whole numbers from 0 to 9.")


class DigitAudioDataset(Dataset):
    def __init__(self, df, data_dir, sample_rate=16000, max_length=16000,
                 n_mels=64, is_train=True):
        validate_manifest(df)
        if sample_rate <= 0 or max_length <= 512 or n_mels < 16:
            raise ValueError("Use a positive sample rate, more than 512 samples and at least 16 mel bands.")
        self.df = df.reset_index(drop=True).copy()
        self.data_dir = Path(data_dir)
        self.sample_rate = sample_rate
        self.max_length = max_length
        self.is_train = is_train
        self.resamplers = {}
        if "label" in self.df:
            self.df["label"] = pd.to_numeric(self.df["label"]).astype(int)

        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=sample_rate, n_fft=1024, hop_length=256, n_mels=n_mels)
        self.amplitude_to_db = T.AmplitudeToDB()
        self.freq_mask = T.FrequencyMasking(freq_mask_param=15)
        self.time_mask = T.TimeMasking(time_mask_param=35)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = self.data_dir / f"{row['id']}.wav"
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if audio.shape[0] == 0 or not np.isfinite(audio).all():
            raise ValueError(f"Audio is empty or contains invalid samples: {path.name}")
        waveform = torch.from_numpy(audio.mean(axis=1)).unsqueeze(0)
        if rate != self.sample_rate:
            if rate not in self.resamplers:
                self.resamplers[rate] = T.Resample(rate, self.sample_rate)
            waveform = self.resamplers[rate](waveform)

        waveform = waveform[:, :self.max_length]
        waveform = torch.nn.functional.pad(waveform, (0, self.max_length - waveform.shape[1]))
        mel = self.amplitude_to_db(self.mel_spectrogram(waveform))
        if self.is_train:
            mel = self.freq_mask(mel)
            mel = self.time_mask(mel)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        if "label" in self.df:
            return mel, torch.tensor(row["label"], dtype=torch.long)
        return mel, row["id"]
