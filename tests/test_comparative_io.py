"""
tests/test_comparative_io.py
Notebook J's module (src/comparative_io.py): the classifier checkpoint holds
the architecture the model has and is never replaced without asking; the
gallery settings are J's own before H's; the cells are cut out and resized
as in training; the export writes exactly the files it lists.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import comparative_io as cio  # noqa: E402


@pytest.fixture(autouse=True)
def no_run_record(monkeypatch):
    import morphisto_audit
    monkeypatch.setattr(morphisto_audit, "_CURRENT_AUDIT", None)


def _model(latent_dim=8, embedding_dim=4, n_classes=3, input_size=16):
    from conditional_autoencoder import ConditionalVoxel3DAutoencoder
    return ConditionalVoxel3DAutoencoder(latent_dim=latent_dim, input_size=input_size,
                                         n_classes=n_classes, embedding_dim=embedding_dim)


class _Ask:
    """Stands in for morphisto_io.AskName: records the question."""

    def __init__(self):
        self.asked = None

    def ask(self, paths, suggestion, write):
        self.asked = (list(paths), suggestion, write)


def test_checkpoint_reads_the_architecture_from_the_model(tmp_path):
    model = _model(latent_dim=8, embedding_dim=4, n_classes=3, input_size=16)
    mapping = {0: 'round', 1: 'long', 2: 'branched'}
    ckpt = cio.checkpoint(model, mapping, n_training_cells=120, accuracy=0.9)
    assert (ckpt['latent_dim'], ckpt['embedding_dim'], ckpt['input_size'],
            ckpt['n_classes'], ckpt['use_film']) == (8, 4, 16, 3, True)
    assert ckpt['n_training_cells'] == 120 and ckpt['accuracy'] == pytest.approx(0.9)

    paths = cio.write_classifier(cio.classifier_paths(tmp_path, 'trained'), model, mapping,
                                 120, 0.9)
    assert sorted(p.name for p in paths.values()) == [
        'class_mapping.pkl', 'classifier_checkpoint.pt', 'classifier_model.pth']
    loaded, loaded_mapping, saved = cio.load_classifier(paths['checkpoint'])
    assert loaded_mapping == mapping and saved['latent_dim'] == 8
    for key, value in model.state_dict().items():
        assert np.array_equal(loaded.state_dict()[key].numpy(), value.numpy()), key


def test_load_classifier_says_when_the_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match='Checkpoint not found'):
        cio.load_classifier(tmp_path / 'nothing.pt')


def test_save_classifier_asks_before_replacing(tmp_path, capsys):
    model, mapping = _model(), {0: 'a', 1: 'b', 2: 'c'}
    paths = cio.classifier_paths(tmp_path, 'pooled')
    ask = _Ask()
    assert cio.save_classifier(paths, ask, model, mapping, 10, 0.5) is True
    assert ask.asked is None and all(p.is_file() for p in paths.values())
    before = {p: p.stat().st_mtime_ns for p in paths.values()}

    assert cio.save_classifier(paths, ask, model, mapping, 10, 0.5) is False
    assert ask.asked is not None                         # asked, nothing replaced
    assert {p: p.stat().st_mtime_ns for p in paths.values()} == before
    ask.asked[2]('v2')                                   # 'Write as new file'
    assert (tmp_path / 'classifier_model_pooled_v2.pth').is_file()
    assert (tmp_path / 'class_mapping_v2.pkl').is_file()
    assert 'classifier_model_pooled_v2.pth' in capsys.readouterr().out


def test_gallery_defaults_are_is_own_before_gs(tmp_path):
    own, g = tmp_path / 'own.json', tmp_path / 'g.json'
    g.write_text('{"frame_size": 300, "ambient": 0.1}', encoding='utf-8')
    assert cio.gallery_defaults([own, g]) == ({'frame_size': 300, 'ambient': 0.1}, g)
    cio.save_gallery_defaults({'frame_size': 250}, own)
    values, path = cio.gallery_defaults([own, g])
    assert path == own and values == {'frame_size': 250}       # never mixed with H's
    assert cio.gallery_defaults([tmp_path / 'none.json']) == ({}, None)


def test_cells_are_cut_out_and_resized_as_in_training():
    volume = np.zeros((6, 8, 8), dtype=np.int32)
    volume[1:3, 1:4, 1:3] = 1
    volume[4:6, 5:8, 2:7] = 3                     # label 2 missing
    seen = []
    masks = cio.extract_masks(volume, progress=lambda d, t: seen.append((d, t)))
    assert [m[0] for m in masks] == [1, 3]
    assert masks[0][1].shape == (2, 3, 2) and masks[0][1].dtype == np.uint8
    assert seen[-1] == (3, 3)
    prepared = cio.prepare_masks(masks, size=16)
    assert prepared.shape == (2, 16, 16, 16) and prepared.max() == pytest.approx(1.0)
    emb = cio.embed(_model(input_size=16), prepared, 'cpu', batch_size=1)
    assert emb.shape == (2, 8)


class _Pipeline:
    class_mapping = {0: 'round', 1: 'long'}
    predicted_classes = np.array([0, 1, 1])
    class_confidences = np.array([0.9, 0.8, 0.7])

    def get_label_ids(self):
        return [5, 6, 7]

    def save_anndata(self, path, results_df=None):
        results_df.to_csv(path)


def _namespace(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig = plt.figure()
    gif = tmp_path / 'preview.gif'
    gif.write_bytes(b'GIF89a')
    reference = {'predicted_classes': np.array([0, 1, 1]), 'confidences': np.ones(3),
                 'condition_name': 'Reference'}
    test = {'predicted_classes': np.array([1, 1]), 'confidences': np.ones(2),
            'condition_name': 'Test'}
    return {
        'pipeline': _Pipeline(),
        'results_df': pd.DataFrame({'cluster': [0, 1, 1]}),
        'reference_classified': {'predicted_classes': np.array([0, 1, 1]),
                                 'confidences': np.array([0.9, 0.8, 0.7]),
                                 'truth': np.array([0, 1, 0])},
        'comparison_data': {'reference_dist': np.array([1, 2]), 'test_dist': np.array([0, 2]),
                            'reference_pct': np.array([33.3, 66.7]),
                            'test_pct': np.array([0.0, 100.0]),
                            'change_pct': np.array([-33.3, 33.3]),
                            'class_p_values': {'round': 0.4, 'long': 0.4},
                            'chi2_p_value': 0.3},
        'reference_results': reference,
        'test_results': test,
        'gallery_gif': gif,
        'summary_figures': {'reference_vs_test_comparison': fig},
    }


def test_export_writes_exactly_the_listed_files(tmp_path):
    ns = _namespace(tmp_path)
    out = tmp_path / 'J_comparative_analysis'
    paths = cio.export_paths(out, ns, list(cio.PARTS), 'v2')
    assert sorted(p.name for p in paths.values()) == sorted([
        'classification_results_v2.csv', 'reference_with_classification_v2.h5ad',
        'comparison_summary_v2.csv', 'comparison_detailed_v2.csv',
        'comparison_shapes_rotating_v2.gif', 'reference_vs_test_comparison_v2.png'])
    cio.export(paths, ns)
    assert sorted(p.name for p in out.iterdir()) == sorted(p.name for p in paths.values())

    table = pd.read_csv(paths['classification'])
    assert list(table.columns) == ['label_id', 'true_class', 'predicted_class', 'confidence',
                                   'anomaly_score', 'is_anomaly']
    assert list(table['true_class']) == ['round', 'long', 'round']
    assert list(pd.read_csv(paths['summary'])['class']) == ['round', 'long']
    assert len(pd.read_csv(paths['detailed'])) == 5
    assert paths['figure 1'].read_bytes()[:4] == b'\x89PNG'
    settings = cio.export_settings(ns)
    assert settings['classes'] == ['round', 'long'] and settings['test_cells'] == 2


def test_classification_without_training_labels_has_no_true_class():
    table = cio.classification_table([1, 2], {0: 'a', 1: 'b'},
                                     {'predicted_classes': [1, 0], 'confidences': [0.5, 0.6],
                                      'truth': None})
    assert 'true_class' not in table.columns and list(table['predicted_class']) == ['b', 'a']


def test_cells_added_by_expand_reference_have_a_blank_true_class(tmp_path):
    table = cio.classification_table([1, 2, 3], {0: 'a', 1: 'b'},
                                     {'predicted_classes': [1, 0, 1],
                                      'confidences': [0.5, 0.6, 0.7], 'truth': [1, 0, -1]})
    assert list(table['true_class'][:2]) == ['b', 'a'] and pd.isna(table['true_class'][2])
    table.to_csv(tmp_path / 't.csv', index=False)
    assert (tmp_path / 't.csv').read_text().splitlines()[3].startswith('3,,b')   # blank cell


def test_export_says_what_is_missing(tmp_path):
    ns = _namespace(tmp_path)
    del ns['gallery_gif'], ns['comparison_data']
    with pytest.raises(ValueError) as err:
        cio.export_paths(tmp_path, ns, ['gallery', 'comparison', 'classification'])
    assert 'Render GIF' in str(err.value) and 'Comparison data' in str(err.value)
    assert set(cio.export_paths(tmp_path, ns, ['classification'])) == {'classification'}
