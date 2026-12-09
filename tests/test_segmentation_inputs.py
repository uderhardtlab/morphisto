"""Tests for segmentation_inputs: the cell mask from IMS channels or channel
expressions, and the watershed seeds (nuclei masks or centroid spheres)."""
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import numpy.testing as npt
import pytest

import segmentation_inputs as si


def _bimodal(seed=0):
    """Dim noisy background (~10) with a bright noisy block (~100)."""
    rng = np.random.default_rng(seed)
    volume = rng.normal(10, 3, (8, 40, 40)).astype(np.float32)
    block = (slice(2, 6), slice(10, 30), slice(10, 30))
    volume[block] = rng.normal(100, 10, volume[block].shape)
    return volume, block


class TestThreshold:
    @pytest.mark.parametrize("method", ["otsu", "li", "triangle", "yen"])
    def test_automatic_methods_split_the_modes(self, method):
        volume, block = _bimodal()
        mask, level = si.threshold_volume(volume, method)
        npt.assert_array_equal(mask, volume > level)
        outside = np.ones(volume.shape, bool)
        outside[block] = False
        assert mask[block].mean() > 0.99 and mask[outside].mean() < 0.01

    def test_mask_channel_and_manual_value(self):
        volume = np.array([[[0, 1, 5, 200]]], np.uint8)
        mask, level = si.threshold_volume(volume, "mask")
        assert level is None and mask.tolist() == [[[False, True, True, True]]]
        mask, level = si.threshold_volume(volume, "manual", 4)
        assert level == 4 and mask.tolist() == [[[False, False, True, True]]]
        with pytest.raises(ValueError):
            si.threshold_volume(volume, "median")


class TestMaskFromChannels:
    def _channels(self):
        a = np.zeros((4, 20, 20), np.float32)
        b = np.zeros_like(a)
        a[:, :10] = 100                                  # left half bright in c0
        b[:, :, :10] = 100                               # top half bright in c2
        return {0: a + 5, 2: b + 5}

    def test_each_channel_thresholded_then_combined(self):
        vols = self._channels()
        mask, levels = si.mask_from_channels("0, 2", vols.__getitem__, "otsu")
        assert mask.dtype == np.uint8 and set(levels) == {"c0", "c2"}
        npt.assert_array_equal(mask.astype(bool), (vols[0] > 50) | (vols[2] > 50))

    def test_composite_is_thresholded_once(self):
        vols = self._channels()
        mask, levels = si.mask_from_channels("c0+c2", vols.__getitem__, "manual", 150)
        assert list(levels) == ["c0+c2"]
        npt.assert_array_equal(mask.astype(bool), (vols[0] + vols[2]) > 150)


class TestSeeds:
    def test_masks_or_centroid_spheres(self):
        nuclei = np.zeros((9, 30, 30), np.int32)
        nuclei[3:6, 3:9, 3:9] = 4
        nuclei[3:6, 18:26, 18:26] = 9
        assert si.seed_labels(nuclei, (1.0, 1.0, 1.0), "masks") is nuclei
        spheres = si.seed_labels(nuclei, (2.0, 0.5, 0.5), "spheres", radius_um=1.0)
        assert set(np.unique(spheres)) == {0, 4, 9}
        assert np.ptp(np.nonzero(spheres == 9)[0]) == 0           # one plane at 2 um
        assert np.ptp(np.nonzero(spheres == 9)[1]) == 4           # +-2 voxels in Y
        tall = si.seed_labels(nuclei, (2.0, 0.5, 0.5), "spheres", radius_um=1.0,
                              z_radius_um=2.0)
        assert np.ptp(np.nonzero(tall == 9)[0]) == 2

    def test_spheres_at_centres_placed_in_f(self):
        nuclei = np.zeros((9, 30, 30), np.int32)
        nuclei[3:6, 3:9, 3:9] = 4
        nuclei[3:6, 18:26, 18:26] = 9
        placed = {9: np.array([4.0, 24.0, 19.0]), 77: np.array([1.0, 1.0, 1.0])}
        spheres = si.seed_labels(nuclei, (1.0, 1.0, 1.0), "spheres", radius_um=1.0,
                                 centroids=placed)
        assert spheres[4, 24, 19] == 9                            # where it was placed
        npt.assert_allclose(np.argwhere(spheres == 9).mean(axis=0), [4, 24, 19])
        npt.assert_allclose(np.argwhere(spheres == 4).mean(axis=0), [4, 5.5, 5.5],
                            atol=0.5)                              # centre of mass
        assert set(np.unique(spheres)) == {0, 4, 9}                # 77: not a nucleus

    def test_split_centres_from_the_classification(self):
        import pandas as pd
        table = pd.DataFrame({"label_id": [3, 5, 6], "class": ["positive"] * 3,
                              "split_from": [0, 2, 2],
                              "centroid_z": [1.0, 2.0, 3.0],
                              "centroid_y": [4.0, 5.0, 6.0],
                              "centroid_x": [7.0, 8.0, 9.0]})
        placed = si.split_centres(table)
        assert sorted(placed) == [5, 6]
        npt.assert_allclose(placed[6], [3.0, 6.0, 9.0])
        assert si.split_centres(None) == {}
        assert si.split_centres(table.drop(columns="split_from")) == {}


def test_input_widgets_grey_out_what_does_not_apply():
    box, w = si.input_widgets()
    assert w["mask_value"].disabled                              # not manual
    w["mask_method"].value = "manual"
    assert not w["mask_value"].disabled
    assert w["seed_radius"].disabled                             # nuclei masks
    w["seed_mode"].value = "spheres"
    assert not w["seed_radius"].disabled and w["seed_z_radius"].disabled
    w["seed_round"].value = False
    assert not w["seed_z_radius"].disabled
    w["mask_channels"].value = "c0+c2+c3"
    values = si.input_values(w)
    assert values["mask_channels"] == "c0+c2+c3" and values["mask_method"] == "manual"
    assert values["seed_mode"] == "spheres"
    assert values["seed_z_radius_um"] == w["seed_z_radius"].value


def test_competing_seeds_are_the_selected_seeds_and_every_other_nucleus():
    """Other nuclei compete with their masks: a sphere would leave a round
    hole in the selected cell around them."""
    nuclei = np.zeros((6, 30, 30), np.int32)
    nuclei[1:5, 2:14, 2:14] = 1                           # selected
    nuclei[1:5, 16:28, 16:28] = 2                         # another class
    nuclei[1:5, 2:14, 16:28] = 3                          # selected
    selected = np.where(np.isin(nuclei, [1, 3]), nuclei, 0)
    seeds = si.seed_labels(selected, (2.0, 0.5, 0.5), "spheres", 2.0)
    competing = si.competing_seeds(seeds, nuclei)
    npt.assert_array_equal(competing == 2, nuclei == 2)   # the other nucleus whole
    for lid in (1, 3):                                    # the selected: their seeds
        npt.assert_array_equal(competing == lid, seeds == lid)
    seeds[3, 15, 15] = 1                                  # a seed reaching into nucleus 2
    nuclei[3, 15, 15] = 2
    assert si.competing_seeds(seeds, nuclei)[3, 15, 15] == 1     # the seed wins
    npt.assert_array_equal(si.competing_seeds(nuclei, nuclei), nuclei)   # class 'all'


def test_the_nucleus_channel_is_an_input():
    box, w = si.input_widgets(nucleus_channel="5")
    assert si.input_values(w)["nucleus_channel"] == "5"
    w["nucleus_channel"].value = " c5 "
    assert si.input_values(w)["nucleus_channel"] == "c5"


def test_the_cell_mask_can_be_the_intensity_selection():
    box, w = si.input_widgets(mask_channels="3", intensity_channels="c0+c2+c3")
    assert si.input_values(w)["mask_channels"] == "3"
    w["mask_same"].value = True
    assert w["mask_channels"].disabled and w["mask_channels"].value == "c0+c2+c3"
    assert si.input_values(w)["mask_channels"] == "c0+c2+c3"
    w["intensity_channels"].value = "4"                         # followed
    assert si.input_values(w)["mask_channels"] == "4"
    w["mask_same"].value = False                                # its own channels back
    assert not w["mask_channels"].disabled and w["mask_channels"].value == "3"


def test_intensity_is_one_channel_or_one_expression():
    vols = {0: np.full((2, 3, 3), 4, np.uint8), 2: np.full((2, 3, 3), 6, np.uint8)}
    assert si.intensity_from_channels("2", vols.__getitem__) is vols[2]
    composite = si.intensity_from_channels("c0+c2", vols.__getitem__)
    assert composite.dtype == np.float32 and (composite == 10).all()
    with pytest.raises(ValueError, match="one"):
        si.intensity_from_channels("0, 2", vols.__getitem__)


def test_threshold_options_list_every_method():
    volume, block = _bimodal()
    options = si.threshold_options({"c0": volume})
    assert [o["method"] for o in options] == ["mask", "otsu", "li", "triangle", "yen"]
    otsu = options[1]
    assert otsu["levels"]["c0"] == pytest.approx(si.threshold_volume(volume, "otsu")[1])
    assert otsu["fraction"] == pytest.approx((volume > otsu["levels"]["c0"]).mean(), abs=0.01)
    assert options[0]["fraction"] == pytest.approx((volume > 0).mean())


def test_split_nuclei_missing_from_the_labels_are_found():
    import pandas as pd

    nuclei = np.zeros((6, 20, 20), np.int32)
    nuclei[2:4, 2:6, 2:6] = 11                            # F's piece 11, as in its labels
    nuclei[2:4, 10:14, 10:14] = 30                        # E's unsplit nucleus
    table = pd.DataFrame({"label_id": [11, 12, 5], "split_from": [3, 30, 0],
                          "centroid_z": [2.5, 2.5, 1.0], "centroid_y": [3.5, 11.5, 1.0],
                          "centroid_x": [3.5, 11.5, 1.0]})
    assert si.split_nuclei_missing(table, nuclei) == [12]  # sits on 30, not on itself
    assert si.split_nuclei_missing(None, nuclei) == []


class TestLatestInputs:
    def test_latest_inputs_takes_the_newest_pair_of_all_folders(self, tmp_path):
        import os
        import time

        f_dir, e_dir = tmp_path / "G_cell_segmentation", tmp_path / "F"
        f_dir.mkdir(), e_dir.mkdir()

        def pair(folder, stem, age):
            tiff = folder / f"{stem}_repaired_nuclei.tif"
            tiff.write_bytes(b"")
            (folder / f"{stem}_classification.csv").write_text("label_id\n")
            os.utime(tiff, (time.time() - age, time.time() - age))
            return tiff, folder / f"{stem}_classification.csv"

        lone = f_dir / "x_0_repaired_nuclei.tif"                 # no table: skipped
        lone.write_bytes(b"")
        pair(e_dir, "e_1", 300)
        newest_e = pair(e_dir, "e_2", 200)
        assert si.latest_inputs([f_dir, e_dir]) == newest_e
        f_export = pair(f_dir, "x_1", 100)                      # G after F
        assert si.latest_inputs([f_dir, e_dir]) == f_export
        assert si.latest_inputs([e_dir, f_dir]) == f_export     # order plays no part
        rerun_e = pair(e_dir, "e_3", 10)                        # F run again
        assert si.latest_inputs([f_dir, e_dir]) == rerun_e
        assert si.latest_inputs([tmp_path / "missing", None]) == (None, None)
