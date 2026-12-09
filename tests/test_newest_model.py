"""widgets.newest_model: the default Model Path of notebook E is the newest
fine-tuned Cellpose model, not the folder or a file beside the models."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import widgets  # noqa: E402


def _file_at(path: Path, mtime: float) -> Path:
    path.write_bytes(b'x')
    os.utime(path, (mtime, mtime))
    return path


def test_newest_model_file_without_extension(tmp_path):
    _file_at(tmp_path / 'nuclei_finetuned_20260730_1414', 1000)
    newest = _file_at(tmp_path / 'nuclei_finetuned_20261014_2201', 2000)
    _file_at(tmp_path / 'nuclei_finetuned_20261014_2201_norm.json', 3000)
    _file_at(tmp_path / 'nuclei_finetuned_20260127_1415_notes.txt', 3000)
    _file_at(tmp_path / 'nuclei_finetuned_20261020_0900_epoch_0100', 3000)
    (tmp_path / 'subfolder').mkdir()
    assert widgets.newest_model(tmp_path) == newest


def test_newest_model_pt_counts(tmp_path):
    _file_at(tmp_path / 'nuclei_finetuned_a', 1000)
    newest = _file_at(tmp_path / 'cpsam_custom.pt', 2000)
    assert widgets.newest_model(tmp_path) == newest


def test_no_model(tmp_path):
    _file_at(tmp_path / 'notes.txt', 1000)
    assert widgets.newest_model(tmp_path) is None
    assert widgets.newest_model(tmp_path / 'missing') is None
