# Spoken Digit Recognition

Classify short audio clips of spoken digits from 0 to 9 using log-mel spectrograms and ResNet-18. This project was developed for EE708: Fundamentals of Data Science & Machine Intelligence at IIT Kanpur.

The model uses torchvision's ResNet-18 architecture with random weights. Its first layer accepts a single spectrogram channel, and its final layer predicts ten digit classes. No pretrained speech encoder is used.

## Approach

1. Convert each recording to mono and resample it to 16 kHz.
2. Pad or trim it to one second.
3. Compute a log-mel spectrogram with 64 mel bands, a 1,024-sample FFT and a 256-sample hop.
4. Apply frequency and time masking during training, then normalize the spectrogram.
5. Train ResNet-18 with AdamW and a cosine learning-rate schedule.

The default setup uses a batch size of 64, a learning rate of 0.001 and 40 epochs. The validation split contains 15% of the data and keeps the class proportions. It is a random clip split, not a speaker-separated split.

## Setup

Use Python 3.11 or 3.12.

```bash
git clone https://github.com/Piyush-Spectro/Spoken-Digit-Recognition.git
cd Spoken-Digit-Recognition
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

The requirements use the matching PyTorch, torchvision and torchaudio versions recorded in the original notebook. For a specific CUDA version, use the matching packages from the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).

## Data

Download the data from the [EE708 digit recognition competition](https://www.kaggle.com/competitions/digitrecognition-ee708), subject to its access rules. Audio and model weights are not included in this repository.

Arrange the files like this:

```text
data/
  train.csv
  train_audio/
    train_000001.wav
    ...
  test_audio/
    ...
```

`train.csv` must have `id` and `label` columns. IDs are filenames without `.wav`, and labels are integers from 0 to 9. The loader also accepts Kaggle's nested `train_audio/train_audio/` folder.

## Training

From the project root:

```bash
python -m src.train --data-dir data --output-dir runs/baseline
```

For Kaggle, replace `data` with `/kaggle/input/competitions/digitrecognition-ee708`. To change the training settings:

```bash
python -m src.train --data-dir data --output-dir runs/experiment-2 \
  --epochs 40 --batch-size 64 --learning-rate 0.001 --seed 42
```

The script chooses CUDA, Apple MPS or CPU when available. You can set `--device cpu`, `--device cuda` or `--device mps` explicitly. CPU training is useful for small checks but will be slower for the full dataset.

Each run saves:

- `best_model.pt`: the best validation checkpoint and preprocessing settings.
- `history.csv`: training and validation loss, accuracy and learning rate per epoch.
- `split.csv`: the exact training and validation split.
- `config.json`: run settings and PyTorch version.

Use an empty output folder for each run. Seeds make runs easier to compare, but results can still differ across devices and library versions.

## Prediction

```bash
python -m src.predict --checkpoint runs/baseline/best_model.pt \
  --audio-dir data/test_audio --output submission.csv
```

For nested Kaggle data, point `--audio-dir` directly to the folder containing the WAV files. Add `--csv path/to/sample_submission.csv` to use its IDs and row order. Without a CSV, predictions are sorted by filename. The output has `id` and `label` columns.

The prediction script also accepts `best_digit_model.pth` checkpoints from the original notebook. It uses the same preprocessing and disables augmentation for predictions.

## Notebook

[spoken_digit_recognition.ipynb](notebooks/spoken_digit_recognition.ipynb) walks through loading a sample, training and creating predictions. It imports the code in `src/` so the notebook and scripts use the same implementation. Run it from a checkout of this repository and update the data path in the first code cell.

## Results

| Result | Value | Source |
|---|---|---|
| Best validation accuracy in the saved log | 99.08% | Epoch 25 in the original notebook output |
| Previously reported validation accuracy | About 99.17% | Original project README; corresponding run log not included |
| Reported Kaggle test score | 99.200% | Original project README; leaderboard export not included |

The saved notebook contains 25 completed epochs from a run configured for 40. Its recorded values are preserved in [results/original_training_log.csv](results/original_training_log.csv). See [results notes](results/README.md) for the source and limits of these numbers. These are historical results, not measurements from the current test suite.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Tests cover resampling, stereo and silent audio, labels and IDs, reproducible initialization, and a short training-to-prediction run on generated audio. They check that the code works; they do not measure speech recognition accuracy. GitHub Actions runs the tests on CPU.

## Files

```text
src/dataset.py       Audio loading and spectrograms
src/model.py         ResNet-18 model
src/train.py         Training and checkpoint saving
src/predict.py       Prediction and CSV export
src/common.py        Device, seed and path helpers
notebooks/           Walkthrough using the same code
results/             Original training log and result notes
tests/               Pipeline tests
```

## References

- [ResNet paper](https://arxiv.org/abs/1512.03385) and [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [SpecAugment paper](https://arxiv.org/abs/1904.08779)
- [torchaudio MelSpectrogram](https://docs.pytorch.org/audio/stable/generated/torchaudio.transforms.MelSpectrogram.html)

Piyush Kumar · Mathematics and Scientific Computing, IIT Kanpur
