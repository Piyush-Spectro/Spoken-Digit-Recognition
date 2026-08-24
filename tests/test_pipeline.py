from argparse import Namespace
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

from src.common import audio_directory, seed_everything
from src.dataset import DigitAudioDataset, validate_manifest
from src.model import get_resnet18_model
from src.predict import predict
from src.train import train


@pytest.fixture(autouse=True)
def small_cpu_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def write_audio(path, rate=16000, stereo=False, duration=0.1):
    time = np.arange(int(rate * duration)) / rate
    audio = (0.2 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    if stereo:
        audio = np.column_stack([audio, audio * 0.5])
    sf.write(path, audio, rate)


@pytest.mark.parametrize('rate,stereo,duration', [(16000, False, 0.1), (8000, True, 1.2)])
def test_audio_features(tmp_path, rate, stereo, duration):
    write_audio(tmp_path / '001.wav', rate, stereo, duration)
    frame = pd.DataFrame({'id':['001'], 'label':[3]})
    dataset = DigitAudioDataset(frame, tmp_path, is_train=False)
    features, label = dataset[0]
    assert features.shape == (1, 64, 63)
    assert features.dtype == torch.float32 and torch.isfinite(features).all()
    assert label.item() == 3
    assert torch.equal(features, dataset[0][0])


def test_silent_audio_stays_finite(tmp_path):
    sf.write(tmp_path / 'silence.wav', np.zeros(16000), 16000)
    features, item = DigitAudioDataset(pd.DataFrame({'id':['silence']}), tmp_path, is_train=False)[0]
    assert torch.isfinite(features).all() and item == 'silence'


@pytest.mark.parametrize('frame', [
    pd.DataFrame({'wrong':['a']}), pd.DataFrame({'id':[]}),
    pd.DataFrame({'id':['a','a']}), pd.DataFrame({'id':['../a']}),
    pd.DataFrame({'id':['a.wav']}), pd.DataFrame({'id':['a'], 'label':[10]}),
    pd.DataFrame({'id':['a'], 'label':[1.5]}), pd.DataFrame({'id':[None]}),
])
def test_invalid_manifest(frame):
    with pytest.raises(ValueError):
        validate_manifest(frame)


def test_missing_audio(tmp_path):
    dataset = DigitAudioDataset(pd.DataFrame({'id':['missing']}), tmp_path, is_train=False)
    with pytest.raises(sf.LibsndfileError):
        dataset[0]


def test_nested_audio_directory(tmp_path):
    nested = tmp_path / 'train_audio' / 'train_audio'
    nested.mkdir(parents=True)
    assert audio_directory(tmp_path, 'train') == nested


def test_seed_repeats_model_initialization():
    seed_everything(42)
    first = get_resnet18_model(device='cpu').conv1.weight.detach().clone()
    seed_everything(42)
    second = get_resnet18_model(device='cpu').conv1.weight.detach()
    assert torch.equal(first, second)


def test_training_and_prediction(tmp_path):
    """Exercise the real ResNet on synthetic audio; this is not an accuracy test."""
    audio = tmp_path / 'train_audio'
    audio.mkdir()
    rows = []
    for digit in range(10):
        for sample in range(3):
            item = f'{digit:02d}_{sample}'
            write_audio(audio / f'{item}.wav')
            rows.append({'id':item, 'label':digit})
    pd.DataFrame(rows).to_csv(tmp_path / 'train.csv', index=False)
    run_dir = tmp_path / 'run'
    args = Namespace(data_dir=str(tmp_path), output_dir=str(run_dir), epochs=1,
                     batch_size=10, learning_rate=1e-3, val_size=1/3, seed=42,
                     num_workers=0, device='cpu')
    history = train(args)
    assert len(history) == 1 and np.isfinite(history[0]['train_loss'])
    assert (run_dir / 'best_model.pt').is_file()
    split = pd.read_csv(run_dir / 'split.csv')
    assert not set(split[split.split == 'train'].id) & set(split[split.split == 'validation'].id)
    assert len(split) == 30
    with pytest.raises(ValueError, match='not empty'):
        train(args)

    sample_csv = tmp_path / 'sample.csv'
    pd.DataFrame({'id':['00_2','00_0'], 'label':[0,0]}).to_csv(sample_csv, index=False)
    prediction_args = Namespace(checkpoint=str(run_dir / 'best_model.pt'), audio_dir=str(audio),
        csv=str(sample_csv), output=str(tmp_path / 'submission.csv'), batch_size=2,
        num_workers=0, device='cpu')
    result = predict(prediction_args)
    assert list(result.id) == ['00_2','00_0']
    assert result.label.between(0,9).all()
    with pytest.raises(ValueError, match='already exists'):
        predict(prediction_args)

    # Retain support for the original notebook's plain state_dict checkpoint.
    checkpoint = torch.load(run_dir / 'best_model.pt', weights_only=True)
    torch.save(checkpoint['model_state_dict'], tmp_path / 'legacy.pth')
    prediction_args.checkpoint = str(tmp_path / 'legacy.pth')
    prediction_args.output = str(tmp_path / 'legacy.csv')
    pd.testing.assert_frame_equal(predict(prediction_args), result)


def test_notebook_has_valid_python_and_no_stale_outputs():
    notebook = nbformat.read(Path(__file__).parents[1] / 'notebooks/spoken_digit_recognition.ipynb', as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            compile(cell.source, '<notebook>', 'exec')
            assert not cell.outputs
