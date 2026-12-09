"""Tests for src/tissue_mask.py: the upper tissue layer of notebook F, from the
top of the signal down to a chosen depth, and the nuclei classified in it."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import numpy.testing as npt
import pytest

import tissue_mask as tm

SPACING = (2.0, 0.5, 0.5)            # Z, Y, X um: 20 um neighbourhood = 40 px


def _tissue(surface, shape):
    """Signal 100 at and below *surface* (stack z per (y, x)), 0 above."""
    z = np.arange(shape[0])[:, None, None]
    return np.where(z >= surface[None], 100, 0).astype(np.uint16)


# ----------------------------------------------------------------------------
# Tissue top
# ----------------------------------------------------------------------------

def test_flat_surface_is_found():
    shape = (30, 60, 120)
    signal = _tissue(np.full(shape[1:], 8), shape)
    npt.assert_allclose(tm.tissue_top(signal, SPACING, 50), 8, atol=0.5)


def test_tilted_surface_is_followed_never_below_the_signal():
    shape = (30, 60, 120)
    surface = 6 + np.indices(shape[1:])[1] / 12            # 6 -> 16 slices along X
    top = tm.tissue_top(_tissue(surface, shape), SPACING, 50)
    # whole slices, smoothed over a nucleus: at most a slice below the signal
    # (and a hair for smoothing the map)
    assert np.all(top <= surface + 1.1)
    # at most the relief within half the neighbourhood (10 um = 20 px) above it
    assert np.all(top >= surface - 20 / 12 - 1)


def test_narrow_gaps_between_nuclei_are_bridged_broad_valleys_followed():
    shape = (30, 60, 200)
    surface = np.full(shape[1:], 8)
    surface[:, 50:54] = 18                  # 2 um gap: signal starts deeper
    surface[:, 100:] = 18                   # 50 um wide valley
    top = tm.tissue_top(_tissue(surface, shape), SPACING, 50)
    npt.assert_allclose(top[:, 52], 8, atol=0.5)
    npt.assert_allclose(top[:, 150], 18, atol=0.5)


def test_top_from_the_last_slice_mirrors_the_first():
    shape = (30, 60, 120)
    surface = 6 + np.indices(shape[1:])[1] / 12
    signal = _tissue(surface, shape)
    first = tm.tissue_top(signal, SPACING, 50, top='first')
    last = tm.tissue_top(signal[::-1], SPACING, 50, top='last')
    npt.assert_allclose(last, shape[0] - 1 - first, atol=1e-6)


def test_columns_without_tissue_nearby_have_no_top():
    shape = (30, 60, 200)
    signal = _tissue(np.full(shape[1:], 8), shape)
    signal[:, :, 60:] = 0                   # tissue only in the first 30 um of X
    top = tm.tissue_top(signal, SPACING, 50)
    assert np.isfinite(top[:, :60]).all()
    assert np.isnan(top[:, 190]).all()


def test_slices_are_smoothed_in_threads_and_come_in_order(monkeypatch):
    import threading
    from scipy import ndimage

    rng = np.random.default_rng(2)
    signal = rng.integers(0, 255, (11, 30, 40)).astype(np.uint8)
    sigma = [tm.SMOOTH_UM / v for v in SPACING[1:]]
    threads = set()
    real = ndimage.gaussian_filter
    monkeypatch.setattr(tm.ndimage, 'gaussian_filter',
                        lambda *a, **k: threads.add(threading.get_ident())
                        or real(*a, **k))
    for top, step in (('first', 1), ('last', 1), ('first', 3)):
        planes = list(tm._smoothed_slices(signal, SPACING, top, step=step, workers=4))
        expected = [real(p.astype(np.float32), sigma)
                    for p in signal[::tm._sign(top)][::step]]
        assert len(planes) == len(expected)
        for plane, want in zip(planes, expected):
            npt.assert_array_equal(plane, want)
    assert len(threads) > 1


def test_the_slab_is_20_um_of_rows_in_the_middle():
    assert tm.slab_rows(200, 0.5) == slice(80, 120)
    assert tm.slab_rows(201, 0.5) == slice(80, 120)
    assert tm.slab_rows(30, 0.5) == slice(0, 30)                 # thinner than the slab


@pytest.mark.parametrize('top, smooth_um, neighbourhood_um', [
    ('first', tm.SMOOTH_UM, tm.NEIGHBOURHOOD_UM), ('last', 5.0, 20.0),
    ('first', 1.0, 6.0)])
def test_the_top_of_some_rows_is_that_of_the_whole_volume(
        top, smooth_um, neighbourhood_um, monkeypatch):
    shape = (24, 400, 80)
    # rough relief: rows far off still reach the slab (a margin short of the
    # map smoothing or of the window gives other values)
    surface = np.random.default_rng(3).integers(2, 20, shape[1:]).astype(float)
    signal = _tissue(surface, shape)
    signal[:, 150:170, 40:] = 0                                       # no tissue near
    signal = signal[::tm._sign(top)]                         # tissue at the top side
    rows = tm.slab_rows(shape[1], SPACING[1])
    whole = tm.tissue_top(signal, SPACING, 50, top, smooth_um, neighbourhood_um)
    heights = []
    real = tm._smoothed_slices
    monkeypatch.setattr(tm, '_smoothed_slices',
                        lambda s, *a, **k: heights.append(s.shape[1])
                        or real(s, *a, **k))
    part = tm.tissue_top(signal, SPACING, 50, top, smooth_um, neighbourhood_um,
                         rows=rows)
    npt.assert_array_equal(part, whole[rows])
    assert heights and heights[0] < shape[1]                          # not the whole Y


def test_auto_threshold_separates_tissue_from_background():
    rng = np.random.default_rng(0)
    shape = (30, 60, 120)
    signal = _tissue(np.full(shape[1:], 8), shape) + rng.integers(0, 5, shape)
    assert 5 < tm.auto_threshold(signal, SPACING) < 100


# ----------------------------------------------------------------------------
# The band and the nuclei in it
# ----------------------------------------------------------------------------

def test_nuclei_inside_the_mask_and_its_safety_zone():
    top_z = np.full((4, 4), 8.0)
    top_z[3, 3] = np.nan                    # no tissue in this column
    centroids = np.array([[5, 1, 1], [7, 1, 1], [9, 1, 1], [12, 1, 1], [14, 1, 1],
                          [9, 3, 3]], float)
    # 10 um = 5 slices: band 8 <= z < 13
    assert tm.inside(centroids, top_z, 10.0, SPACING).tolist() == \
        [False, False, True, True, False, False]
    # safety zone of 4 um = 2 slices above the top: the mask starts at z 6
    assert tm.inside(centroids, top_z, 10.0, SPACING, safety_um=4.0).tolist() == \
        [False, True, True, True, False, False]


def test_mask_from_the_last_slice_reaches_down_to_lower_z():
    top_z = np.full((4, 4), 21.0)
    centroids = np.array([[22, 1, 1], [20, 1, 1], [17, 1, 1], [15, 1, 1]], float)
    assert tm.inside(centroids, top_z, 10.0, SPACING, top='last').tolist() == \
        [False, True, True, False]
    assert tm.inside(centroids, top_z, 10.0, SPACING, top='last',
                     safety_um=2.0).tolist() == [True, True, True, False]


@pytest.mark.parametrize('top, top_level, band_rows, safety_rows', [
    ('first', 8.0, range(8, 13), [6, 7]),
    ('last', 21.0, range(17, 22), [22, 23])])
def test_mask_volume_and_projection(top, top_level, band_rows, safety_rows):
    top_z = np.full((5, 6), top_level)
    expected = np.zeros(30, np.uint8)
    expected[list(band_rows)] = tm.BAND
    expected[safety_rows] = tm.SAFETY
    mask = tm.mask_volume(top_z, 10.0, SPACING, 30, top=top, safety_um=4.0)
    assert mask.dtype == np.uint8 and mask.shape == (30, 5, 6)
    npt.assert_array_equal(mask, np.broadcast_to(expected[:, None, None], mask.shape))
    band, safety = tm.mask_projection(top_z, 10.0, SPACING, 30, top=top, safety_um=4.0)
    npt.assert_array_equal(band, np.broadcast_to((expected == tm.BAND)[:, None], (30, 6)))
    npt.assert_array_equal(safety,
                           np.broadcast_to((expected == tm.SAFETY)[:, None], (30, 6)))


@pytest.mark.parametrize('dtype', [np.uint16, np.int32, np.uint64])
def test_label_centroids_are_ndimage_centres_of_mass(dtype):
    from scipy import ndimage

    rng = np.random.default_rng(4)
    labels = np.zeros((9, 50, 70), dtype)
    for lid in rng.choice(np.arange(1, 400), 40, replace=False):     # ids with gaps
        z, y, x = rng.integers(0, 7), rng.integers(0, 44), rng.integers(0, 62)
        labels[z:z + rng.integers(1, 3), y:y + rng.integers(1, 7),
               x:x + rng.integers(1, 9)] = lid
    present = np.unique(labels)[1:]
    ids, centroids = tm.label_centroids(labels)
    assert ids.tolist() == present.tolist()
    npt.assert_allclose(centroids, ndimage.center_of_mass(labels > 0, labels, present))
    ids, centroids = tm.label_centroids(np.zeros((3, 4, 5), dtype))
    assert ids.size == 0 and centroids.shape == (0, 3)


def test_label_centroids_and_restriction():
    labels = np.zeros((10, 8, 8), np.int32)
    labels[1:3, 1:3, 1:3] = 4
    labels[6:8, 4:6, 4:6] = 9
    ids, centroids = tm.label_centroids(labels)
    assert ids.tolist() == [4, 9]
    npt.assert_allclose(centroids, [[1.5, 1.5, 1.5], [6.5, 4.5, 4.5]])
    kept = tm.restrict(labels, [4])
    assert kept.dtype == labels.dtype
    assert set(np.unique(kept)) == {0, 4} and (kept[labels == 4] == 4).all()
    assert set(np.unique(labels)) == {0, 4, 9}                    # input untouched


# ----------------------------------------------------------------------------
# Notebook panel
# ----------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_saved_defaults(monkeypatch):
    """Panels start from their own defaults, not the user's saved ones."""
    monkeypatch.setattr(tm.TissueMaskPanel, 'DEFAULTS', '_test_no_saved_tissue_defaults')


PANEL_SHAPE = (16, 40, 60)


def _panel_data(tmp_path, shape=PANEL_SHAPE):
    """IMS with tissue from z 4 (c0) and noise (c1); nuclei centred at z 6,
    10 and 14 (y 18 - 38)."""
    from ims_writer import write_ims
    from channel_expression import parse_channel_specs
    rng = np.random.default_rng(1)
    tissue = _tissue(np.full(shape[1:], 4), shape)
    noise = rng.integers(0, 50, shape).astype(np.uint16)
    path = tmp_path / 'stack.ims'
    write_ims(path, np.stack([tissue, noise]), voxel_um=SPACING,
              channel_names=['Hoechst', 'CD34'], build_pyramid=False)
    labels = np.zeros(shape, np.int32)
    for lid, z in ((1, 6), (2, 10), (3, 14)):
        labels[z - 1:z + 1, 10 + 8 * lid:14 + 8 * lid, 20:24] = lid
    file_info = {'nuclei_path': str(path), 'nuclei_specs': parse_channel_specs('c0'),
                 'intensity_path': None, 'voxel_spacing': SPACING}
    return labels, file_info


def test_panel_defaults_to_the_nucleus_channel(tmp_path):
    labels, file_info = _panel_data(tmp_path)
    panel = tm.TissueMaskPanel(labels, file_info)
    assert panel.file.value == file_info['nuclei_path']
    assert panel.channels.value == 'c0'
    assert 'Hoechst' in panel.channel_names.value
    # the window that fills dips between nuclei; 'surface' stays the saved key
    assert panel.surface.description == 'Gap bridging (um):'
    assert 'surface' in panel.settings()


def test_panel_previews_and_applies_the_mask(tmp_path):
    labels, file_info = _panel_data(tmp_path)
    panel = tm.TissueMaskPanel(labels, file_info)
    panel.depth.value = 6.0                          # 3 slices: band z 4-6
    panel.preview_button.click()
    assert panel.preview_button.button_style != 'danger', panel.preview_button.tooltip
    assert panel.image.value                         # the XZ projection
    assert '1 of 3 nuclei' in panel.status.value
    assert panel.threshold.disabled and 0 < panel.threshold.value < 100   # auto
    panel.depth.value = 14.0                         # band z 4-10: nuclei 1, 2
    assert '2 of 3 nuclei' in panel.status.value
    assert panel.labels is labels                    # nothing applied yet
    panel.apply_button.click()
    assert set(np.unique(panel.labels)) == {0, 1, 2}
    assert set(np.unique(labels)) == {0, 1, 2, 3}    # the notebook's labels untouched
    assert tm.labels_to_classify(labels, panel) is panel.labels
    panel.remove_button.click()
    assert panel.labels is labels


def test_preview_computes_the_mid_slab_only_apply_the_whole_volume(tmp_path,
                                                                   monkeypatch):
    labels, file_info = _panel_data(tmp_path, shape=(16, 120, 60))
    labels[5:7, 58:62, 20:24] = 4                    # centred in the slab, y 40 - 80
    calls = []
    real = tm.tissue_top
    monkeypatch.setattr(tm, 'tissue_top',
                        lambda *a, **k: calls.append(k.get('rows')) or real(*a, **k))
    panel = tm.TissueMaskPanel(labels, file_info)
    panel.depth.value = 6.0                          # 3 slices: band z 4-6
    panel.preview_button.click()
    assert panel.preview_button.button_style != 'danger', panel.preview_button.tooltip
    assert calls == [slice(40, 80)]
    assert '1 of 1 nuclei' in panel.status.value     # nucleus 4, the only one in it
    assert panel.image.value
    panel.apply_button.click()
    assert calls[-1] is None                         # the whole volume
    assert set(np.unique(panel.labels)) == {0, 1, 4}
    assert '2 of 4 nuclei will be classified' in panel.status.value


def test_safety_zone_takes_in_nuclei_just_above_the_top(tmp_path):
    labels, file_info = _panel_data(tmp_path)
    labels[1:3, 2:6, 40:44] = 4                      # centroid z 1.5, the top is at 4
    panel = tm.TissueMaskPanel(labels, file_info)
    panel.depth.value, panel.safety.value = 6.0, 4.0     # 2 slices above: z 2-3
    panel.preview_button.click()
    assert '1 of 4 nuclei' in panel.status.value
    panel.safety.value = 6.0                             # 3 slices above: z 1-3
    assert '2 of 4 nuclei' in panel.status.value
    panel.apply_button.click()
    assert set(np.unique(panel.labels)) == {0, 1, 4}
    assert panel.applied_mask.shape == labels.shape
    assert set(np.unique(panel.applied_mask)) == {0, tm.BAND, tm.SAFETY}


def test_panel_recomputes_the_top_when_the_smoothing_changes(tmp_path, monkeypatch):
    calls = []
    real = tm.tissue_top
    monkeypatch.setattr(tm, 'tissue_top', lambda *a, **k: calls.append(k) or real(*a, **k))
    labels, file_info = _panel_data(tmp_path)
    panel = tm.TissueMaskPanel(labels, file_info)
    assert (panel.blur.value, panel.surface.value) == (tm.SMOOTH_UM, tm.NEIGHBOURHOOD_UM)
    panel.preview_button.click()
    panel.blur.value = 1.5
    panel.surface.value = 8.0
    assert [(c['smooth_um'], c['neighbourhood_um']) for c in calls] == \
        [(tm.SMOOTH_UM, tm.NEIGHBOURHOOD_UM), (1.5, tm.NEIGHBOURHOOD_UM), (1.5, 8.0)]


def test_preview_shows_busy_while_a_settings_change_is_computed(tmp_path, monkeypatch):
    # a change recomputes at once; on a full volume that takes a while, and a
    # Preview pressed meanwhile waits for it: the button must say so
    labels, file_info = _panel_data(tmp_path)
    panel = tm.TissueMaskPanel(labels, file_info)
    seen = []

    def watch(name):
        real = getattr(tm, name)

        def call(*args, **kwargs):
            button = panel.preview_button
            seen.append((name, (button.description, button.disabled)))
            return real(*args, **kwargs)
        monkeypatch.setattr(tm, name, call)

    for name in ('tissue_top', 'preview_png'):
        watch(name)
    panel.preview_button.click()
    panel.surface.value = 8.0                        # tissue top again
    panel.depth.value = 10.0                         # the mask only
    panel.channels.value = 'c1'                      # another signal
    assert ('tissue_top', ('Computing...', True)) in seen
    assert {busy for _, busy in seen} == {('Computing...', True)}, seen
    assert len([s for s in seen if s[0] == 'tissue_top']) == 3
    assert (panel.preview_button.description, panel.preview_button.disabled) == \
        ('Preview', False)


def test_mask_is_shown_and_kept_up_to_date_in_napari(tmp_path):
    import os
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    napari = pytest.importorskip('napari')
    labels, file_info = _panel_data(tmp_path)
    panel = tm.TissueMaskPanel(labels, file_info)
    panel.depth.value, panel.safety.value = 5.0, 5.0     # band z 4-6, safety z 2-3
    panel.preview_button.click()
    viewer = napari.Viewer(show=False)
    try:
        panel.show_in(viewer)
        assert tm.SIGNAL_LAYER in viewer.layers
        column = viewer.layers[tm.MASK_LAYER].data[:, 0, 0]
        assert [column[z] for z in (1, 2, 5, 6, 7)] == [0, tm.SAFETY, tm.BAND, tm.BAND, 0]
        panel.depth.value = 11.0                         # band down to z 9
        column = viewer.layers[tm.MASK_LAYER].data[:, 0, 0]
        assert (column[9], column[10]) == (tm.BAND, 0)
    finally:
        viewer.close()
    panel.depth.value = 13.0                             # viewer gone: stop updating
    assert panel._viewer is None


def test_the_applied_mask_follows_the_settings_until_removed(tmp_path):
    labels, file_info = _panel_data(tmp_path)
    panel = tm.TissueMaskPanel(labels, file_info)
    changes = []
    panel.on_change(lambda: changes.append(panel.applied_mask))
    panel.depth.value = 6.0                          # band z 4-6: nucleus 1
    panel.preview_button.click()
    assert changes == []                             # nothing applied yet
    panel.apply_button.click()
    assert set(np.unique(panel.labels)) == {0, 1} and len(changes) == 1
    panel.depth.value = 14.0                         # band z 4-10: nuclei 1, 2
    assert set(np.unique(panel.labels)) == {0, 1, 2}
    npt.assert_array_equal(panel.applied_mask, tm.mask_volume(
        panel._top_z, 14.0, SPACING, PANEL_SHAPE[0], panel.top.value, panel.safety.value))
    assert panel.applied_settings['depth'] == 14.0 and 'depth 14 um' in panel.status.value
    assert len(changes) == 2
    panel.remove_button.click()
    assert panel.applied_mask is None and changes[-1] is None
    panel.depth.value = 6.0                          # removed: no longer followed
    assert panel.applied_mask is None and panel.labels is labels and len(changes) == 3


def test_a_new_signal_is_read_once_previewed(tmp_path):
    labels, file_info = _panel_data(tmp_path)
    panel = tm.TissueMaskPanel(labels, file_info)
    assert not panel.channels.continuous_update      # read on Enter, not per key
    panel.channels.value = 'c1'                      # not previewed yet: nothing read
    assert panel._signal is None
    panel.channels.value = 'c0'
    panel.preview_button.click()
    found = panel.status.value
    panel.channels.value = 'c1'                      # the noise channel
    assert panel._signal_key[1] == 'c1' and panel.status.value != found
    assert panel.preview_button.button_style != 'danger'


def test_mask_of_other_labels_is_not_applied(tmp_path):
    labels, file_info = _panel_data(tmp_path)
    panel = tm.TissueMaskPanel(labels, file_info)
    panel.preview_button.click()
    panel.apply_button.click()
    reloaded = labels.copy()                         # the load cell was re-run
    assert tm.labels_to_classify(reloaded, panel) is reloaded
    assert tm.labels_to_classify(labels, None) is labels


def test_the_applied_settings_are_recorded_for_notebook_g(tmp_path):
    labels, file_info = _panel_data(tmp_path)
    panel = tm.TissueMaskPanel(labels, file_info)
    record = tmp_path / 'x_20261027_1504_tissue_mask.json'
    assert tm.save_record(record, panel, labels) is None          # nothing applied
    panel.blur.value, panel.surface.value = 2.0, 8.0
    panel.depth.value, panel.safety.value = 6.0, 2.0
    panel.preview_button.click()
    panel.apply_button.click()
    panel.depth.value = 14.0                                      # moved after Apply
    assert tm.save_record(record, panel, labels.copy()) is None   # other labels
    assert tm.save_record(record, panel, labels) == record
    saved = tm.load_record(record)
    assert saved['depth'] == 14.0 and saved['channels'] == 'c0'   # as applied now
    assert saved['file'] == file_info['nuclei_path']
    csv = tmp_path / 'x_20261027_1504_classification.csv'
    assert tm.find_record(csv) == record
    assert tm.find_record(tmp_path / 'other_classification.csv') is None
    assert tm.find_record(None) is None

    f_panel = tm.SegmentationMaskPanel(labels, {'voxel_spacing': SPACING},
                                       record=saved)
    assert (f_panel.file.value, f_panel.channels.value) == (file_info['nuclei_path'], 'c0')
    assert (f_panel.blur.value, f_panel.surface.value) == (2.0, 8.0)
    assert (f_panel.depth.value, f_panel.safety.value) == (14.0, 2.0)
    assert f_panel.threshold.value == saved['threshold'] and f_panel.auto.value
    assert "notebook F's run" in f_panel.status.value
    f_panel.preview_button.click()
    f_panel.apply_button.click()
    assert 'watershed' in f_panel.status.value
    assert f_panel.applied_mask.shape == labels.shape
    no_record = tm.SegmentationMaskPanel(labels, {'voxel_spacing': SPACING})
    assert "Notebook F's default settings" in no_record.status.value
    assert no_record.channels.value == '0'
    nucleus = tm.SegmentationMaskPanel(labels, {'voxel_spacing': SPACING,
                                                'nuclei_channel': '5'})
    assert nucleus.channels.value == '5'                          # G's nuclei channel


def test_panel_refuses_a_signal_of_another_shape(tmp_path):
    labels, file_info = _panel_data(tmp_path)
    panel = tm.TissueMaskPanel(labels[:, :, :50], file_info)
    panel.preview_button.click()
    assert panel.preview_button.button_style == 'danger'
    assert 'shape' in panel.preview_button.tooltip


# ----------------------------------------------------------------------------
# Surface rows
# ----------------------------------------------------------------------------

def _rows_panel(tmp_path, record=None, panel_class=None):
    """Panel over tissue from z 4 with nucleus 4 lining it in the slab
    (y 40 - 80) and nucleus 5 beneath; nuclei 1 - 3 a row each, outside it."""
    labels, file_info = _panel_data(tmp_path, shape=(16, 120, 60))
    labels[5:7, 58:62, 20:24] = 4
    labels[9:11, 66:70, 20:24] = 5
    panel = (panel_class or tm.TissueMaskPanel)(labels, file_info, record)
    return labels, panel


def test_surface_rows_keep_the_first_rows(tmp_path):
    labels, panel = _rows_panel(tmp_path)
    assert panel.keep.value == 'band' and panel.rows.disabled
    panel.keep.value = 'rows'
    assert panel.depth.disabled and panel.safety.disabled and not panel.rows.disabled
    panel.rows.value = 1
    panel.preview_button.click()
    assert panel.preview_button.button_style != 'danger', panel.preview_button.tooltip
    assert 'Row 1: 1 of 2 nuclei kept' in panel.status.value     # the slab's: 4 and 5
    panel.rows.value = 2
    assert 'Rows 1-2: 2 of 2 nuclei kept' in panel.status.value
    assert panel.labels is labels                                 # nothing applied yet
    panel.apply_button.click()
    assert panel.apply_button.button_style != 'danger', panel.apply_button.tooltip
    assert set(np.unique(panel.labels)) == {0, 1, 2, 4, 5}
    assert panel.applied_rows == {1: 1, 2: 2, 3: 3, 4: 1, 5: 2}
    assert 'rows 1-2' in panel.status.value and '4 of 5 nuclei' in panel.status.value
    mask = panel.applied_mask
    assert mask.shape == labels.shape and set(np.unique(mask)) == {0, tm.BAND}
    assert (mask[labels == 4] == tm.BAND).all() and not mask[labels == 3].any()
    assert not mask[:3].any()                                     # the joint space
    assert panel.applied_settings['keep'] == 'rows' and panel.applied_settings['rows'] == 2
    panel.keep.value = 'band'                                     # follows: the band again
    assert panel.applied_rows is None and panel.applied_settings['keep'] == 'band'


def test_the_rows_go_into_the_export(tmp_path):
    import pandas as pd

    labels, panel = _rows_panel(tmp_path)
    results = pd.DataFrame({'label_id': [1, 2, 5, 9, 12], 'split_from': [0, 0, 0, 4, 0]})
    assert tm.add_surface_rows(results, panel, labels) is results    # nothing applied
    panel.keep.value = 'rows'
    panel.preview_button.click()
    panel.apply_button.click()
    out = tm.add_surface_rows(results, panel, labels)
    # 9: a piece of the split nucleus 4; 12: not known to the mask
    assert out['surface_row'].tolist() == [1, 2, 2, 1, 0]
    assert not out['at_gap'].any()                     # tissue all over: no gaps
    assert 'surface_row' not in results
    assert tm.add_surface_rows(results, panel, labels.copy()) is results  # other labels
    panel.keep.value = 'band'
    assert tm.add_surface_rows(results, panel, labels) is results


def test_notebook_g_keeps_the_same_rows(tmp_path):
    labels, panel = _rows_panel(tmp_path)
    panel.keep.value, panel.rows.value = 'rows', 1
    panel.preview_button.click()
    panel.apply_button.click()
    record = tmp_path / 'x_tissue_mask.json'
    assert tm.save_record(record, panel, labels) == record
    _, f_panel = _rows_panel(tmp_path, tm.load_record(record), tm.SegmentationMaskPanel)
    assert (f_panel.keep.value, f_panel.rows.value) == ('rows', 1)
    f_panel.preview_button.click()
    f_panel.apply_button.click()
    assert f_panel.apply_button.button_style != 'danger', f_panel.apply_button.tooltip
    np.testing.assert_array_equal(f_panel.applied_mask, panel.applied_mask)
    assert 'watershed' in f_panel.status.value


def test_an_old_record_keeps_the_band(tmp_path):
    record = {'channels': 'c0', 'top': 'first', 'depth': 6.0}           # before rows
    _, panel = _rows_panel(tmp_path, record, tm.SegmentationMaskPanel)
    assert panel.keep.value == 'band' and panel.depth.value == 6.0


def test_nuclei_at_gap_columns_are_flagged_in_the_export(tmp_path):
    import pandas as pd
    from types import SimpleNamespace

    labels = np.zeros((4, 4, 4), np.int32)
    panel = SimpleNamespace(source=labels, applied_rows={1: 1, 2: 1, 3: 2},
                            applied_at_gap={2, 3})
    results = pd.DataFrame({'label_id': [1, 2, 3, 7], 'split_from': [0, 0, 0, 2]})
    out = tm.add_surface_rows(results, panel, labels)
    assert out['surface_row'].tolist() == [1, 1, 2, 1]
    assert out['at_gap'].tolist() == [False, True, True, True]   # 7: a piece of 2


def test_both_keeps_the_rows_within_the_band(tmp_path):
    # rows: 1, 4 -> 1; 2, 5 -> 2; 3 -> 3.  Centroids z 5.5 (1, 4), 9.5 (2, 5), 13.5 (3)
    labels, panel = _rows_panel(tmp_path)
    panel.keep.value = 'both'
    assert not (panel.depth.disabled or panel.safety.disabled or panel.rows.disabled)
    panel.depth.value, panel.rows.value = 6.0, 2             # band z 4 - 6
    panel.preview_button.click()
    assert panel.preview_button.button_style != 'danger', panel.preview_button.tooltip
    assert 'Rows 1-2, depth 6 um, safety 5 um: 1 of 2 nuclei kept' in panel.status.value
    panel.depth.value = 14.0                                  # band z 4 - 10
    assert ': 2 of 2 nuclei kept' in panel.status.value
    panel.apply_button.click()
    assert panel.apply_button.button_style != 'danger', panel.apply_button.tooltip
    assert set(np.unique(panel.labels)) == {0, 1, 2, 4, 5}
    assert panel.applied_rows == {1: 1, 2: 2, 3: 3, 4: 1, 5: 2}
    panel.rows.value = 1                                      # follows: row 1 in the band
    assert set(np.unique(panel.labels)) == {0, 1, 4}
    panel.rows.value, panel.depth.value = 3, 6.0              # all rows, the band cuts
    assert set(np.unique(panel.labels)) == {0, 1, 4}
    mask = panel.applied_mask
    assert set(np.unique(mask)) <= {0, tm.BAND, tm.SAFETY}
    assert (mask[labels == 4] == tm.BAND).all() and not mask[labels == 5].any()
    assert not mask[labels == 2].any()                        # row 2, below the band
    assert panel.applied_settings['keep'] == 'both'
