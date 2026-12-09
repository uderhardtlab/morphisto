"""Labels-layer versions in napari: picker, export, refinement panel."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

napari = pytest.importorskip("napari")
pytest.importorskip("ipywidgets")

import label_layers as ll  # noqa: E402
import label_refinement_panel as lrp  # noqa: E402

SCALE = (0.5, 0.25, 0.25)


@pytest.fixture
def viewer():
    v = napari.Viewer(show=False)
    yield v
    v.close()


def _labels():
    labels = np.zeros((8, 30, 30), np.uint16)
    labels[3:5, 10:14, 5:9] = 1
    labels[3:5, 10:14, 12:16] = 1                       # split label
    labels[3:5, 20:24, 20:24] = 2
    return labels


class TestPicker:
    def test_follows_layers_and_keeps_choice(self, viewer):
        viewer.add_image(np.zeros((4, 4, 4)), name='Nuclei')
        viewer.add_labels(np.zeros((4, 4, 4), int), name='Segmentation')
        viewer.add_labels(np.zeros((4, 4, 4), int), name='_review_highlight')
        picker = ll.labels_layer_picker(viewer, 'Repair:')
        assert list(picker.options) == ['Segmentation'] and picker.value == 'Segmentation'
        viewer.add_labels(np.zeros((4, 4, 4), int), name='Refined (both)')
        assert 'Refined (both)' in picker.options
        assert picker.value == 'Segmentation'            # choice kept
        picker.value = 'Refined (both)'
        viewer.add_labels(np.zeros((4, 4, 4), int), name=ll.REPAIRED)
        assert picker.value == 'Refined (both)'
        viewer.layers.remove('Refined (both)')
        assert picker.value == ll.REPAIRED                # first preferred present

    def test_repair_note(self, viewer):
        viewer.add_labels(np.zeros((4, 4, 4), int), name='Segmentation')
        assert ll.repair_note(viewer, 'Segmentation') == ''
        viewer.add_labels(np.zeros((4, 4, 4), int), name=ll.REPAIRED)
        assert ll.REPAIRED in ll.repair_note(viewer, 'Segmentation')
        assert ll.repair_note(viewer, ll.REPAIRED) == ''


class TestExport:
    def test_exports_picked_layer_with_tag_and_spacing(self, viewer, tmp_path):
        viewer.add_labels(_labels(), name='Segmentation')
        refined = _labels() * 2
        viewer.add_labels(refined, name='Refined (both)')
        panel = ll.ExportPanel(viewer, SCALE, 'sample')
        panel.w_layer.value = 'Refined (both)'
        path = panel.export(tmp_path)
        assert path.name.startswith('sample_refined-both_') and path.suffix == '.tif'
        with tifffile.TiffFile(path) as tif:
            assert np.array_equal(tif.asarray(), refined)
            assert tif.imagej_metadata['spacing'] == pytest.approx(SCALE[0])
        assert ll.export_tag(ll.REPAIRED) == 'repaired'

    def test_centroids_of_exported_layer(self, viewer, tmp_path):
        viewer.add_labels(_labels(), name='Segmentation')
        viewer.add_labels(_labels() * 3, name='Refined (both)')
        panel = ll.ExportPanel(viewer, SCALE, 'sample')
        panel.w_layer.value = 'Refined (both)'
        panel.w_centroids.value = True
        path = panel.export(tmp_path)
        assert panel.centroids_path == path.with_name(f'{path.stem}_centroids.csv')
        table = pd.read_csv(panel.centroids_path)
        assert list(table['label']) == [3, 6]                 # ids of the exported layer
        panel.w_centroids.value = False
        panel.export(tmp_path)
        assert panel.centroids_path is None

    def test_paths_keep_the_time_last(self, tmp_path):
        """An addition joins the layer tag: the name still ends in date and
        time (label_lineage tells an E repair by that ending)."""
        import re as _re
        import label_lineage
        paths = ll.export_paths(tmp_path, 'sample', ll.REPAIRED, 'v2_new',
                                stamp='20261208_141502')
        assert paths['labels'].name == 'sample_repaired-v2-new_20261208_141502.tif'
        assert paths['centroids'].name == 'sample_repaired-v2-new_20261208_141502_centroids.csv'
        assert paths['lineage'] == label_lineage.lineage_path(paths['labels'])
        assert _re.search(label_lineage._E_REPAIR_TAG, paths['labels'].stem)
        plain = ll.export_paths(tmp_path, 'sample', 'Segmentation', centroids=False,
                                stamp='20261208_141502')
        assert list(plain) == ['labels', 'lineage']
        assert plain['labels'].name == 'sample_segmentation_20261208_141502.tif'

    def test_writes_exactly_the_planned_files(self, viewer, tmp_path):
        viewer.add_labels(_labels(), name='Segmentation')
        panel = ll.ExportPanel(viewer, SCALE, 'sample')
        panel.w_centroids.value = False
        paths = panel.plan(tmp_path / 'out', 'mine')
        assert set(paths) == {'labels', 'lineage'}
        assert panel.write(paths) == {}                       # no ledger root: not repaired
        assert sorted(p.name for p in (tmp_path / 'out').iterdir()) == sorted(
            p.name for p in paths.values())
        assert panel.export_settings()['layer'] == 'Segmentation'

    def test_plan_without_a_labels_layer_says_why(self, viewer, tmp_path):
        panel = ll.ExportPanel(viewer, SCALE, 'sample')
        with pytest.raises(ValueError, match='No labels layer'):
            panel.plan(tmp_path)

    def test_refuses_ids_beyond_uint16(self, tmp_path):
        with pytest.raises(ValueError):
            ll.save_labels_tiff(tmp_path / 'x.tif', np.array([[[70000]]], np.uint32), SCALE)


class TestCentroids:
    def test_centre_and_volume_per_label(self):
        table = ll.label_centroids(_labels(), SCALE).set_index('label')
        assert list(table.index) == [1, 2]
        two = table.loc[2]
        assert (two.z, two.y, two.x) == (3.5, 21.5, 21.5)
        assert (two.z_um, two.y_um, two.x_um) == pytest.approx((1.75, 5.375, 5.375))
        assert two.volume_voxels == 32
        assert two.volume_um3 == pytest.approx(32 * 0.5 * 0.25 * 0.25)
        assert table.loc[1].x == 10.0                         # between the two pieces

    def test_matches_regionprops(self):
        from skimage.measure import regionprops

        rng = np.random.default_rng(0)
        labels = rng.integers(0, 40, (6, 25, 30)).astype(np.uint16)
        labels[labels == 7] = 0                               # an id that is absent
        table = ll.label_centroids(labels, SCALE)
        props = regionprops(labels)
        assert list(table['label']) == [p.label for p in props]
        np.testing.assert_allclose(table[['z', 'y', 'x']].to_numpy(),
                                   [p.centroid for p in props])
        assert list(table['volume_voxels']) == [p.area for p in props]

    def test_empty_volume(self):
        table = ll.label_centroids(np.zeros((3, 4, 4), np.uint16), SCALE)
        assert len(table) == 0 and 'volume_um3' in table.columns


class TestRefinementPanel:
    def test_adds_refined_layer_and_bridges(self, viewer):
        labels = _labels()
        image = np.where(labels > 0, 500.0, 100.0).astype(np.float32)
        cellprob = np.where(labels > 0, 3.0, -3.0).astype(np.float32)
        viewer.add_labels(labels, name='Segmentation', scale=SCALE)
        panel = lrp.RefinementPanel(viewer, image, SCALE, cellprob=cellprob)
        panel.w_signal.value = 'cellprob'
        name = panel.run()
        assert name == 'Refined (cellprob)'
        refined = viewer.layers[name].data
        assert np.array_equal(viewer.layers['Segmentation'].data, labels)  # untouched
        from scipy import ndimage as ndi
        assert ndi.label(refined == 1)[1] == 1
        assert len(viewer.layers[lrp.BRIDGES].data) == 1
        np.testing.assert_allclose(viewer.layers[name].scale, SCALE)

    def test_growth_default_covers_one_z_plane(self, viewer, monkeypatch):
        monkeypatch.setattr(lrp.mw, 'load_defaults', lambda *a, **k: False)
        labels = _labels()
        viewer.add_labels(labels, name='Segmentation')
        coarse = lrp.RefinementPanel(viewer, labels.astype(np.float32), (2.0, 0.46, 0.46))
        fine = lrp.RefinementPanel(viewer, labels.astype(np.float32), (0.3, 0.12, 0.12))
        assert coarse.w_grow.value == 2.0 and fine.w_grow.value == 1.5

    def test_stain_only_without_cellprob(self, viewer):
        labels = _labels()
        viewer.add_labels(labels, name='Segmentation')
        panel = lrp.RefinementPanel(viewer, labels.astype(np.float32), SCALE)
        assert [v for _, v in panel.w_signal.options] == ['intensity']
        assert panel.w_cellprob.disabled and not panel.w_stain.disabled


@pytest.fixture
def sample_ws(tmp_path, monkeypatch):
    """E's results folder of a sample workspace in tmp_path, while the shared
    workspace setting (redirected, left unchanged) names another workspace."""
    import json

    import workspace
    persisted = tmp_path / 'persisted'
    persisted.mkdir()
    config = tmp_path / 'workspace.json'
    config.write_text(json.dumps({'working_directory': str(persisted)}))
    monkeypatch.setattr(workspace, '_CONFIG_PATH', config)
    before = config.read_bytes()
    ws = tmp_path / 'SLCko'
    yield ws / 'E_nuclear_segmentation', ws / 'label_ledger'
    assert config.read_bytes() == before
    assert not any(persisted.iterdir())


class TestExportLineage:
    def test_export_writes_lineage_auto(self, viewer, sample_ws):
        import label_lineage
        d_folder, ledger = sample_ws
        viewer.add_labels(_labels(), name='Segmentation')
        panel = ll.ExportPanel(viewer, SCALE, 'sample')
        path = panel.export(d_folder)
        record = label_lineage.read(path)
        assert record['stage'] == 'E-auto' and record['input'] is None
        assert record['id_floor'] == 2 and record['sample'] == 'sample'
        assert not ledger.exists()

    def test_export_of_repaired_layer_saves_root_beside_its_export(
            self, viewer, sample_ws):
        import label_lineage
        d_folder, ledger = sample_ws
        auto = _labels()
        viewer.add_labels(auto, name='Segmentation')
        repaired = auto.copy()
        repaired[0:2, 0:3, 0:3] = 7
        viewer.add_labels(repaired, name=ll.REPAIRED,
                          metadata={'repaired_from': 'Segmentation'})
        panel = ll.ExportPanel(viewer, SCALE, 'sample')
        panel.w_layer.value = ll.REPAIRED
        path = panel.export(d_folder)
        record = label_lineage.read(path)
        [root] = ledger.glob('*.tif')                 # in the export's workspace
        assert root == label_lineage.save_root(auto, 'sample', ledger)
        assert record['stage'] == 'E-repair' and record['input'] == str(root)
        assert record['id_floor'] == 7
        assert label_lineage.read(root)['stage'] == 'E-auto'
        assert panel.root_path == root                  # saved by this export
        assert panel.write(panel.plan(d_folder, 'again')) == {}   # saved before: untouched

    def test_repaired_without_source_layer_still_exports(
            self, viewer, sample_ws, caplog):
        d_folder, ledger = sample_ws
        viewer.add_labels(_labels(), name=ll.REPAIRED,
                          metadata={'repaired_from': 'Gone'})
        panel = ll.ExportPanel(viewer, SCALE, 'sample')
        panel.w_layer.value = ll.REPAIRED
        path = panel.export(d_folder)
        assert path.is_file() and not path.with_name(path.stem + '_lineage.json').exists()
        assert 'lineage' in caplog.text and not ledger.exists()


def test_repair_layer_records_its_source(viewer):
    import repair_widget as rw
    viewer.add_labels(_labels(), name='Refined (both)')
    from types import SimpleNamespace
    cls = rw.RepairWidget
    widget = SimpleNamespace(viewer=viewer, scale=SCALE,
                             labels_layer_name='Refined (both)')       # no Qt widget
    for method in ('_source_layer_name', '_get_labels', '_update_labels'):
        setattr(widget, method, getattr(cls, method).__get__(widget))
    labels, name = widget._get_labels()
    assert name == 'Refined (both)'
    widget._update_labels(labels)
    assert viewer.layers[ll.REPAIRED].metadata['repaired_from'] == 'Refined (both)'
