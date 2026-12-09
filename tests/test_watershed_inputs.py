"""Tests for watershed_inputs: the crop is dragged in napari; the signals the
watershed can flood are computed for it and compared; the watershed settings
pick one, show its landscape and preview the segmentation on the crop --
computed as the G notebook's full-volume cells compute them."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root), str(_root / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import numpy.testing as npt  # noqa: E402
import pytest  # noqa: E402
from scipy import ndimage  # noqa: E402
from skimage import segmentation  # noqa: E402

import watershed_inputs as wi  # noqa: E402

SPACING = (2.0, 0.5, 0.5)
YELLOW, GREY = (1.0, 1.0, 0.0, 1.0), (0.5, 0.5, 0.5, 1.0)


def _volume():
    rng = np.random.default_rng(0)
    mask = np.zeros((12, 40, 50), bool)
    mask[2:10, 5:35, 5:45] = True
    seeds = np.zeros(mask.shape, np.int32)
    seeds[5:7, 12:15, 12:15] = 1
    seeds[5:7, 25:28, 35:38] = 2
    seeds[5, 2, 2] = 3                                   # outside the mask: forced in
    intensity = rng.random(mask.shape).astype(np.float32)
    membrane = (1.0 - intensity) * mask
    return mask, seeds, intensity, membrane


def _names(viewer=None, **extra):
    mask, seeds, intensity, membrane = _volume()
    names = {"binary_mask": mask, "seed_labels": seeds, "nuclei_labels": seeds,
             "nuclei_labels_full": seeds, "all_seed_labels": seeds,
             "intensity_norm": intensity,
             "intensity_channel": intensity, "membrane_channel": membrane,
             "voxel_spacing": SPACING, "ims_path": "x.ims"}
    if viewer is not None:
        names["viewer"] = viewer
    names.update(extra)
    return names


def _signals(names, **kwargs):
    kwargs.setdefault("channel_names", ["c0", "c1"])
    kwargs.setdefault("defaults", {"mode": "3d"})
    kwargs.setdefault("model_names", ["cpsam_v2", "mine"])
    return wi.CropSignals(names, **kwargs)


def _tick(panel, *which):
    for name, box in panel.checks.items():
        box.value = name in which


@pytest.fixture
def viewer():
    napari = pytest.importorskip("napari")
    viewer = napari.Viewer(show=False)
    yield viewer
    viewer.close()


class _Runs(list):
    """(do_3d, fill_holes) per Cellpose run; ``calls`` keeps the image, the
    nuclei, the anisotropy and the model of each."""

    def __init__(self):
        super().__init__()
        self.calls = []


@pytest.fixture
def fake_cellpose(monkeypatch):
    runs = _Runs()

    def run(image, nuclei, do_3d, fill_holes=True, anisotropy=None, model="cpsam_v2",
            reference=None):
        runs.append((do_3d, fill_holes))
        runs.calls.append({"image": image, "nuclei": np.array(nuclei),
                           "anisotropy": anisotropy, "model": model,
                           "reference": reference})
        shape = (image[0] if isinstance(image, list) else image).shape
        rng = np.random.default_rng(len(runs))
        n = 3 if do_3d else 2
        return (rng.normal(size=shape).astype(np.float32),
                rng.normal(size=(n,) + shape).astype(np.float32))

    monkeypatch.setattr(wi, "run_cellpose", run)
    return runs


def _channel(channel, shape):
    return (np.random.default_rng(10 + channel).random(shape) * 200).astype(np.uint8)


@pytest.fixture
def fake_ims(monkeypatch):
    """IMS channels of the crop; records the channels read."""
    reads = []

    def read(ims_path, channel, region):
        reads.append(channel)
        return _channel(channel, tuple(r.stop - r.start for r in region))

    monkeypatch.setattr(wi, "read_ims_box", read)
    return reads


def _expected_edges(names, region, channels, sigma, fill=True):
    """1 - the full-volume cell's edge map, over the crop."""
    from cell_segmentation import multichannel_edge_map
    mask = names["binary_mask"]
    full = multichannel_edge_map([_channel(c, mask.shape) for c in channels], mask,
                                 SPACING, nuclei=names["nuclei_labels_full"] if fill
                                 else None, sigma_um=sigma)
    return 1.0 - full[region]


# -- the formulas -----------------------------------------------------------
def test_crop_region_cut_at_the_edges():
    assert wi.crop_region((6, 20, 25), (8, 16, 10), (12, 40, 50)) == (
        slice(2, 10), slice(12, 28), slice(20, 30))
    assert wi.crop_region((1, 2, 48), (8, 16, 10), (12, 40, 50)) == (
        slice(0, 5), slice(0, 10), slice(43, 50))


def test_distance_3d_and_per_slice():
    mask, seeds, _, _ = _volume()
    d3 = wi.normalised_distance(mask, seeds, "3d", SPACING)
    ref = ndimage.distance_transform_edt(mask, sampling=SPACING)
    npt.assert_allclose(d3, ref / ref.max(), atol=1e-6)
    d2 = wi.normalised_distance(mask, seeds, "2d", SPACING)
    flooded = mask | (seeds > 0)
    for z in (0, 5):
        ref = ndimage.distance_transform_edt(flooded[z], sampling=SPACING[1:])
        npt.assert_allclose(d2[z], ref / ref.max() if ref.max() else ref, atol=1e-6)


def test_surface():
    d = np.array([0.0, 0.5, 1.0], np.float32)
    s = np.array([1.0, 0.0, 0.5], np.float32)
    npt.assert_allclose(wi.surface(d, s, 0.25), -0.75 * d - 0.25 * s)
    npt.assert_allclose(wi.surface(d, None, 0.25), -d)


def test_flood_3d_at_once_2d_slice_by_slice():
    """As skimage's watershed where no cell would close a loop: away from
    the seeds."""
    mask, seeds, intensity, _ = _volume()
    flooded = mask | (seeds > 0)
    landscape = (ndimage.distance_transform_edt(seeds == 0) + 0.01 * intensity
                 ).astype(np.float32)
    npt.assert_array_equal(
        wi.flood(landscape, seeds, flooded, "3d"),
        segmentation.watershed(landscape, markers=seeds, mask=flooded, connectivity=1))
    planes = wi.flood(landscape, seeds, flooded, "2d")
    assert planes.dtype == np.int32 and planes.shape == mask.shape
    npt.assert_array_equal(planes[5], segmentation.watershed(
        landscape[5], markers=seeds[5], mask=flooded[5]))
    assert not planes[0].any()                                    # no seeds there


def _rivals():
    """The seeds plus a negative nucleus (4) next to seed 1."""
    mask, seeds, intensity, _ = _volume()
    rivals = seeds.copy()
    rivals[5:7, 12:15, 19:22] = 4
    return mask, seeds, rivals, intensity


@pytest.mark.parametrize("mode", ["3d", "2d"])
def test_flood_keeps_the_selected_class_after_the_neighbours_competed(mode):
    mask, seeds, rivals, intensity = _rivals()
    area = mask | (rivals > 0)
    kept = wi.flood(intensity, rivals, area, mode, keep=[1, 2, 3])
    everyone = wi.flood(intensity, rivals, area, mode)
    npt.assert_array_equal(kept, np.where(everyone == 4, 0, everyone))
    alone = wi.flood(intensity, seeds, mask | (seeds > 0), mode)
    assert 0 < (kept == 1).sum() < (alone == 1).sum()            # 4 took its share


@pytest.mark.parametrize("mode", ["3d", "2d"])
def test_flood_closes_no_loops(mode):
    """A cell flooding around an obstacle stops where its fronts meet."""
    mask = np.ones((5, 21, 21), bool)
    mask[:, 8:13, 8:13] = False
    seeds = np.zeros(mask.shape, np.int32)
    seeds[:, 10, 2] = 1
    landscape = np.abs(np.indices(mask.shape)[2] - 2).astype(np.float32)
    assert (segmentation.watershed(landscape, seeds, mask=mask, connectivity=1) == 1).all(
        where=mask)                                       # skimage: rings
    cells = wi.flood(landscape, seeds, mask, mode)
    for plane in cells == 1:
        npt.assert_array_equal(ndimage.binary_fill_holes(plane), plane)
    assert 0 < (mask & (cells == 0)).sum() <= 5 * 8


def test_other_nuclei_compete_are_flooded_around_or_ignored():
    """Nucleus 4 of another class next to seed 1, partly out of the mask: it
    seeds and claims its territory, it is a hole of its own shape, or it is
    not there at all -- seed 1 floods the signal through it."""
    mask, seeds, rivals, intensity = _rivals()
    seeds[5, 12, 19] = 1                                  # seed 1 reaches into nucleus 4
    rivals[5, 12, 19] = 1
    other = rivals == 4
    mask[6, 14, 19:22] = False                            # part of nucleus 4 out of the mask
    signal = np.ones(mask.shape, np.float32)

    def setup(choice, **extra):
        return wi.flood_setup(choice, mask, seeds, rivals, signal, 0.5, nuclei=rivals,
                              **extra)

    markers, area, keep = setup("compete")
    assert markers is rivals and list(keep) == [1, 2, 3]
    npt.assert_array_equal(area, mask | (rivals > 0))
    markers, area, keep = setup("around")
    assert markers is seeds and keep is None
    npt.assert_array_equal(area, (mask & ~other) | (seeds > 0))
    around = wi.flood(intensity, markers, area, "3d")
    markers, area, keep = setup("ignore")
    assert markers is seeds and keep is None
    npt.assert_array_equal(area, mask | (seeds > 0))      # nucleus 4: no part at all
    ignored = wi.flood(intensity, markers, area, "3d")
    core = other & (np.indices(mask.shape)[2] >= 20)      # its bright middle too
    assert not around[other].any() and ignored[core & mask].any()
    assert not ignored[~mask & (seeds == 0)].any()


@pytest.mark.parametrize("choice", ["compete", "around", "ignore"])
def test_the_tissue_mask_cuts_the_area_sharply(choice):
    """Last of all, the tissue mask: nothing floods outside it, seeds
    included -- the cells are cut where it ends."""
    mask, seeds, rivals, intensity = _rivals()
    tissue = np.zeros(mask.shape, np.uint8)
    tissue[:, :14] = 1                                    # cuts through seed 1 (rows 12-14)
    tissue[:, 14:20] = 2                                  # the safety zone counts too
    _, area, _ = wi.flood_setup(choice, mask, seeds, rivals, nuclei=rivals)
    _, cut, _ = wi.flood_setup(choice, mask, seeds, rivals, nuclei=rivals, tissue=tissue)
    npt.assert_array_equal(cut, area & (tissue > 0))
    assert (seeds[:, 14:20] == 1).any() and not cut[:, 20:].any()
    with pytest.raises(ValueError, match="Other nuclei"):
        wi.flood_setup("absorb", mask, seeds, rivals)


def test_every_seed_floods_its_own_nucleus():
    """A sphere seed inside a nucleus the cell area leaves out (a cytoplasm
    signal has a hole there) still reaches its cell through the nucleus; a
    nucleus without a seed stays out."""
    shape = (5, 30, 30)
    zz, yy, xx = np.indices(shape)
    r2 = (yy - 15) ** 2 + (xx - 15) ** 2
    nucleus = np.where((r2 <= 36) & (zz >= 1) & (zz <= 3), 7, 0).astype(np.int32)
    nuclei = nucleus.copy()
    nuclei[2, 1:3, 1:3] = 9                                   # no seed
    mask = (r2 <= 144) & (nucleus == 0)                       # cytoplasm: a hole there
    seeds = np.zeros(shape, np.int32)
    seeds[2, 14:17, 14:17] = 7                                # a small sphere at the centre
    alone = wi.flood(np.zeros(shape, np.float32), seeds, wi.cell_area(mask, seeds), "3d")
    assert (alone == 7).sum() == (seeds == 7).sum()           # boxed in: stays the sphere
    area = wi.cell_area(mask, seeds, nuclei=nuclei)
    npt.assert_array_equal(area, mask | (nucleus > 0) | (seeds > 0))
    cells = wi.flood(np.zeros(shape, np.float32), seeds, area, "3d")
    assert (cells == 7).sum() > (nucleus > 0).sum()           # through to the cytoplasm


def test_cell_area_is_the_mask_where_the_signal_reaches_the_threshold():
    mask, seeds, intensity, _ = _volume()
    npt.assert_array_equal(wi.cell_area(mask, seeds), mask | (seeds > 0))
    cellprob = intensity * 4 - 2
    npt.assert_array_equal(wi.cell_area(mask, seeds, cellprob, 0.5),
                           mask & (cellprob >= 0.5) | (seeds > 0))
    flat = np.zeros_like(intensity)                     # at its minimum: no limit
    npt.assert_array_equal(wi.cell_area(mask, seeds, flat, 0.0), mask | (seeds > 0))


def _two_cells_flows(n):
    """Unit flows to the centres of two cells side by side along X (3D: dZ,
    dY, dX; 2D per plane: dY, dX), at the network's scale (x5)."""
    z, y, x = np.mgrid[0:6, 0:16, 0:40].astype(np.float32)
    parts = [3.0 - z, 8.0 - y, np.where(x < 20, 10.0, 30.0) - x][3 - n:]
    norm = np.sqrt(sum(p ** 2 for p in parts)) + 1e-6
    return np.stack([5 * p / norm for p in parts])


@pytest.mark.parametrize("n", [3, 2])
def test_flow_divergence_parts_at_cell_borders_and_meets_at_centres(n):
    div = wi.flow_divergence(_two_cells_flows(n))
    assert div.shape == (6, 16, 40) and div.dtype == np.float32
    assert div[3, 8, 10] < 0 and div[3, 8, 30] < 0                 # the centres
    assert div[3, 8, 20] > 0 and div[3, 8, 19] > 0                 # the border


def test_cellpose_landscapes():
    rng = np.random.default_rng(1)
    cellprob = (rng.normal(size=(6, 16, 40)) * 3).astype(np.float32)
    flows = _two_cells_flows(3)
    distance = rng.random(cellprob.shape).astype(np.float32)

    def land(mode, weight=0.25, dist_weight=0.0):
        return wi.cellpose_landscape(cellprob, flows, distance, mode, weight, dist_weight)

    cp, dv = land("cellprob"), land("divergence")
    for part, source in ((cp, -cellprob), (dv, wi.flow_divergence(flows))):
        assert part.min() >= 0 and part.max() <= 1
        ordered = part.ravel()[np.argsort(source.ravel(), kind="stable")]
        assert np.all(np.diff(ordered) >= -1e-6)                  # low inside cells
    npt.assert_allclose(land("combined"), 0.25 * dv + 0.75 * cp, atol=1e-6)
    eps = 1e-7
    npt.assert_allclose(land("combined", 0.25, 0.3),
                        0.7 * np.power(land("combined") + eps, 0.3 + 1.4 * 0.3)
                        + 0.3 * np.power(1 - distance + eps, 0.3 + 1.4 * 0.7), atol=1e-5)
    with pytest.raises(ValueError, match="Unknown"):
        land("gradient")


@pytest.fixture
def fake_network(monkeypatch):
    """The model of the shared pass (cellpose_network): voxel-local output;
    records the weights loaded and each network input."""
    import cellpose_network as cn
    from test_cellpose_network import LocalModel
    record = {"loaded": [], "evals": []}

    class Recording(LocalModel):
        def eval(self, x, **kwargs):
            record["evals"].append((np.array(x), kwargs))
            return super().eval(x, **kwargs)

    def load(model):
        record["loaded"].append(model)
        return Recording()

    monkeypatch.setattr(cn, "load_model", load)
    return record


def _scaled(volume, low, high):
    return (volume.astype(np.float32) - low) / (high - low)


def _ims_file(tmp_path):
    path = tmp_path / "x.ims"
    path.write_bytes(b"image")
    return path


@pytest.mark.parametrize("fill", [True, False])
def test_run_cellpose_fills_the_nuclear_holes_only_if_asked(fake_network, fill):
    from cell_segmentation import fill_nuclear_holes
    from normalization import tissue_range
    mask, seeds, intensity, _ = _volume()
    wi.run_cellpose(intensity, seeds, True, fill_holes=fill, anisotropy=4.0)
    image, kwargs = fake_network["evals"][0]
    expected = fill_nuclear_holes(intensity, seeds) if fill else intensity
    # F's pass: scaled by the tissue range of the input as given
    npt.assert_allclose(image[:, 0], _scaled(expected, *tissue_range(intensity)),
                        rtol=1e-5, atol=1e-5)
    assert kwargs["anisotropy"] == 4.0 and kwargs["do_3D"] is True
    assert kwargs["normalize"] is False and kwargs["tile_overlap"] == 0.5


def test_a_crop_is_scaled_by_the_reference_and_the_input_left_alone(fake_network):
    mask, seeds, intensity, _ = _volume()
    before = intensity.copy()
    crop = intensity[2:8, 5:30, 5:40]                   # a view, as the notebook passes
    wi.run_cellpose(crop, seeds[2:8, 5:30, 5:40], True, fill_holes=False,
                    reference=[(0.2, 0.7)])
    image, _ = fake_network["evals"][0]
    npt.assert_allclose(image[:, 0], _scaled(before[2:8, 5:30, 5:40], 0.2, 0.7),
                        rtol=1e-5, atol=1e-5)
    npt.assert_array_equal(intensity, before)
    wi.run_cellpose(crop, seeds[2:8, 5:30, 5:40], False, fill_holes=False)   # 2D
    npt.assert_array_equal(intensity, before)


def test_cellpose_models_lists_the_cellpose4_models(tmp_path):
    for name, size in (("mine", 2000), ("cpsam_v2", 2000), ("old_cp3", 10),
                       ("gui_models.txt", 2000), ("size_cyto3.npy", 2000)):
        (tmp_path / name).write_bytes(b"0" * size)
    assert wi.cellpose_models(tmp_path, min_bytes=1000) == ["cpsam_v2", "mine"]
    assert wi.cellpose_models(tmp_path / "missing") == ["cpsam_v2"]


def test_models_folder_weights_go_to_the_shared_pass_by_path(fake_network, tmp_path,
                                                             monkeypatch):
    monkeypatch.setenv("CELLPOSE_LOCAL_MODELS_PATH", str(tmp_path))
    (tmp_path / "mine").write_bytes(b"0")
    mask, seeds, intensity, _ = _volume()
    wi.run_cellpose(intensity, seeds, True, model="mine")
    wi.run_cellpose(intensity, seeds, True, model="cpsam_v2")       # pretrained: by name
    assert fake_network["loaded"] == [str(tmp_path / "mine"), "cpsam_v2"]


def test_three_channels_go_in_as_cellpose_channels(fake_network):
    from cell_segmentation import fill_nuclear_holes
    from normalization import tissue_range
    mask, seeds, intensity, _ = _volume()
    channels = [intensity, intensity * 2, intensity * 3]
    wi.run_cellpose(channels, seeds, True)
    image, kwargs = fake_network["evals"][0]
    assert image.shape == (12, 3, 40, 50) and kwargs["channel_axis"] == 1
    assert kwargs["z_axis"] == 0
    npt.assert_allclose(image[:, 1], _scaled(fill_nuclear_holes(intensity * 2, seeds),
                                             *tissue_range(intensity * 2)),
                        rtol=1e-5, atol=1e-5)
    cellprob, flows = wi.run_cellpose(channels, seeds, False)          # 2D
    image, kwargs = fake_network["evals"][1]
    assert image.shape == (12, 3, 40, 50) and kwargs["z_axis"] is None
    assert cellprob.shape == (12, 40, 50) and flows.shape == (2, 12, 40, 50)
    assert cellprob.dtype == flows.dtype == np.float32


def test_the_full_volume_is_saved_and_reused(fake_network, tmp_path):
    mask, seeds, intensity, _ = _volume()
    ims = _ims_file(tmp_path)
    settings = _cellpose_settings(fill="none", aniso=True)
    first = wi.full_volume_cellpose(settings, ims, intensity, "4", seeds, seeds, SPACING)
    assert (tmp_path / "cellpose_network" / "x_cp3d_c4.npz").is_file()
    assert fake_network["evals"][0][1]["anisotropy"] == 4.0        # from the voxel size
    again = wi.full_volume_cellpose(settings, ims, intensity, "4", seeds, seeds, SPACING)
    assert len(fake_network["evals"]) == 1                          # reused
    for a, b in zip(again, first):
        npt.assert_array_equal(a, b)
        assert a.dtype == np.float32


def test_filled_nuclear_holes_are_saved_on_request_and_reused(fake_network, tmp_path):
    from cell_segmentation import fill_nuclear_holes
    from normalization import tissue_range
    mask, seeds, intensity, _ = _volume()
    every = np.where(seeds > 0, seeds + 100, 0)
    ims = _ims_file(tmp_path)

    def run(nuclei):
        return wi.full_volume_cellpose(_cellpose_settings(fill="all"), ims, intensity,
                                       "4", seeds, nuclei, SPACING)

    first = run(every)
    assert not first.saved and not (tmp_path / "cellpose_network").exists()
    image, _ = fake_network["evals"][0]
    npt.assert_allclose(image[:, 0], _scaled(fill_nuclear_holes(intensity, every),
                                             *tissue_range(intensity)),
                        rtol=1e-5, atol=1e-5)
    path = first.save()
    assert path == tmp_path / "cellpose_network" / "x_cp3d_c4_filled-all.npz"
    assert first.saved and first.save() == path                   # once
    again = run(every)
    assert len(fake_network["evals"]) == 1 and again.saved         # reused
    for a, b in zip(again, first):
        npt.assert_array_equal(a, b)
        assert a.dtype == np.float32
    other = every.copy()
    other[other == 101] = 0                                       # other nuclei filled
    assert not run(other).saved and len(fake_network["evals"]) == 2


def test_an_unfilled_output_is_saved_by_itself(fake_network, tmp_path):
    mask, seeds, intensity, _ = _volume()
    ims = _ims_file(tmp_path)
    output = wi.full_volume_cellpose(_cellpose_settings(fill="none"), ims, intensity,
                                     "4", seeds, seeds, SPACING)
    path = tmp_path / "cellpose_network" / "x_cp3d_c4.npz"
    assert output.saved and output.path == path
    stamp = path.stat().st_mtime_ns
    assert output.save() == path and path.stat().st_mtime_ns == stamp


def test_the_full_volume_reads_the_cellpose_channels(fake_network, tmp_path, monkeypatch):
    import segmentation_inputs
    shape = _volume()[0].shape
    monkeypatch.setattr(segmentation_inputs, "ims_loader",
                        lambda path: lambda c: _channel(c, shape))
    ims = _ims_file(tmp_path)
    wi.full_volume_cellpose(_cellpose_settings(fill="none", channels="0, c1+c2"), ims,
                            None, "4", None, None, SPACING)
    assert (tmp_path / "cellpose_network" / "x_cp3d_c0,c1+c2.npz").is_file()
    with pytest.raises(ValueError, match="up to 3"):
        wi.full_volume_cellpose(_cellpose_settings(fill="none", channels="0, 1, 2, 3"),
                                ims, None, "4", None, None, SPACING)


class _Value:
    def __init__(self, value):
        self.value = value


def _cellpose_settings(mode="3d", fill="class", aniso=False, model="cpsam_v2",
                       channels=""):
    return {"mode": _Value(mode), "cellpose_fill": _Value(fill),
            "cellpose_anisotropy": _Value(aniso), "cellpose_model": _Value(model),
            "cellpose_channels": _Value(channels)}


@pytest.mark.parametrize("mode, fill, aniso, expected", [
    ("3d", "class", True, (True, True, "class", 4.0)),
    ("3d", "all", False, (True, True, "all", None)),
    ("2d", "none", True, (False, False, "class", None)),        # 2D: no anisotropy
])
def test_run_cellpose_with_the_panel_options(fake_cellpose, mode, fill, aniso,
                                             expected):
    intensity = np.zeros((2, 3, 4), np.float32)
    wi.run_cellpose_with(_cellpose_settings(mode, fill, aniso, model="mine"),
                         intensity, "class", "all", SPACING)
    call = fake_cellpose.calls[0]
    assert fake_cellpose[0] + (str(call["nuclei"]), call["anisotropy"]) == expected
    assert call["image"] is intensity and call["model"] == "mine"


def test_cellpose_channels_replace_the_intensity(fake_cellpose):
    reads = []

    def load(channel):
        reads.append(channel)
        return np.full((2, 3, 4), channel, np.uint8)

    wi.run_cellpose_with(_cellpose_settings(channels="0, c1+c2"), None, "class",
                         "all", SPACING, load=load)
    image = fake_cellpose.calls[0]["image"]
    assert sorted(reads) == [0, 1, 2] and len(image) == 2
    npt.assert_array_equal(image[1], 3.0)
    with pytest.raises(ValueError, match="up to 3"):
        wi.run_cellpose_with(_cellpose_settings(channels="0, 1, 2, 3"), None, "class",
                             "all", SPACING, load=load)


# -- signals for the crop ---------------------------------------------------
class TestCropSignals:
    def test_starts_with_the_saved_defaults(self):
        panel = _signals(_names(), defaults={"signal": "cellpose", "mode": "2d",
                                             "edge_channels": ["c1"], "edge_sigma": 2.0})
        ticked = {name for name, box in panel.checks.items() if box.value}
        assert ticked == {"cytoplasm", "membrane", "distance", "cellpose"}
        assert panel.mode.value == "2d"
        assert panel.edge_channels.value == (1,) and panel.edge_sigma.value == 2.0

    def test_edge_channels_come_back_by_position_when_names_repeat(self):
        unnamed = ["(name not specified)"] * 3
        panel = _signals(_names(), channel_names=unnamed,
                         defaults={"edge_channels": unnamed[:2], "edge_channel_ids": [0, 2]})
        assert panel.edge_channels.value == (0, 2)

    def test_the_edge_and_cellpose_options_are_framed(self):
        panel = _signals(_names())
        for frame, member in ((panel.edge_frame, panel.edge_channels),
                              (panel.cellpose_frame, panel.cellpose_model)):
            assert frame.layout.border and member in frame.children
        assert panel.edge_frame in panel.widget.children[3].children

    def test_calculate_shows_the_ticked_signals(self, viewer):
        names = _names(viewer)
        panel = _signals(names)
        _tick(panel, "cytoplasm", "membrane")
        panel.calculate()
        shown = {l.name for l in viewer.layers}
        assert {"crop: mask", "crop: cytoplasm", "crop: membrane"} <= shown
        assert "crop: distance" not in shown and "crop: landscape" not in shown
        region = panel.region
        npt.assert_allclose(viewer.layers["crop: membrane"].translate,
                            [s.start * v for s, v in zip(region, SPACING)])
        npt.assert_array_equal(viewer.layers["crop: cytoplasm"].data,
                               names["intensity_norm"][region])
        npt.assert_array_equal(
            viewer.layers["crop: mask"].data,
            (names["binary_mask"] | (names["seed_labels"] > 0))[region])

    def test_distance_follows_the_mode_on_the_full_volumes_scale(self):
        # the full-volume cells' distance over the crop, not the crop's own
        names = _names()
        panel = _signals(names)
        region = panel.region
        mask, seeds = names["binary_mask"], names["seed_labels"]
        for mode in ("3d", "2d"):
            panel.mode.value = mode
            npt.assert_allclose(panel.get("distance"),
                                wi.normalised_distance(mask, seeds, mode, SPACING)[region])

    def test_computed_signals_are_kept(self, viewer, fake_cellpose, fake_ims):
        names = _names(viewer)
        panel = _signals(names)
        panel.edge_channels.value = (0, 1)
        _tick(panel, "edges", "cellpose")
        panel.calculate()
        panel.calculate()
        assert fake_cellpose == [(True, True)] and fake_ims == [0, 1]
        panel.mode.value = "2d"                   # Cellpose again, the edges stay
        assert fake_cellpose == [(True, True), (False, True)] and fake_ims == [0, 1]
        npt.assert_allclose(viewer.layers["crop: edges"].data,
                            _expected_edges(names, panel.region, (0, 1), 1.0), atol=1e-6)

    def test_edge_smoothing_updates_the_layer_at_once(self, viewer, fake_ims):
        names = _names(viewer)
        panel = _signals(names)
        assert panel.edge_sigma.continuous_update is False       # on release
        panel.edge_channels.value = (0, 1)
        _tick(panel, "edges")
        panel.calculate()
        panel.edge_sigma.value = 2.0                              # no 'Calculate'
        npt.assert_allclose(viewer.layers["crop: edges"].data,
                            _expected_edges(names, panel.region, (0, 1), 2.0), atol=1e-6)
        assert fake_ims == [0, 1]                                 # channels kept
        assert "2.0 um" in panel.status.value

    def test_edge_channels_update_reading_only_the_new_one(self, viewer, fake_ims):
        names = _names(viewer)
        panel = _signals(names)
        panel.edge_channels.value = (0,)
        _tick(panel, "edges")
        panel.calculate()
        panel.edge_channels.value = (0, 1)
        assert fake_ims == [0, 1]
        npt.assert_allclose(viewer.layers["crop: edges"].data,
                            _expected_edges(names, panel.region, (0, 1), 1.0), atol=1e-6)

    def test_hole_filling_starts_from_the_defaults(self):
        panel = _signals(_names(), defaults={"edge_fill_holes": False})
        assert panel.edge_fill.value is False and panel.cellpose_fill.value == "class"
        assert panel.cellpose_anisotropy.value is False
        assert _signals(_names(), defaults={"cellpose_fill_holes": False}
                        ).cellpose_fill.value == "none"                 # older defaults
        assert _signals(_names(), defaults={"cellpose_fill": "all",
                                            "cellpose_anisotropy": True}
                        ).cellpose_anisotropy.value is True

    def test_anisotropy_applies_to_3d_only(self):
        panel = _signals(_names())
        _tick(panel, "cellpose")
        assert "4.0x" in panel.cellpose_anisotropy.description
        assert not panel.cellpose_anisotropy.disabled
        panel.mode.value = "2d"
        assert panel.cellpose_anisotropy.disabled
        _tick(panel)
        panel.mode.value = "3d"
        assert panel.cellpose_anisotropy.disabled                    # Cellpose unticked

    def test_edges_without_hole_filling_update_at_once(self, viewer, fake_ims):
        names = _names(viewer)
        panel = _signals(names)
        panel.edge_channels.value = (0, 1)
        _tick(panel, "edges")
        panel.calculate()
        panel.edge_fill.value = False
        npt.assert_allclose(viewer.layers["crop: edges"].data,
                            _expected_edges(names, panel.region, (0, 1), 1.0, fill=False),
                            atol=1e-6)

    def test_cellpose_hole_filling_runs_cellpose_again(self, viewer, fake_cellpose):
        seeds = _volume()[1]
        every = np.where(seeds > 0, seeds + 100, 0)                # all classes
        names = _names(viewer, nuclei_labels_full=every)
        panel = _signals(names)
        _tick(panel, "cellpose")
        panel.edge_fill.value = False                     # not Cellpose's switch
        panel.calculate()
        panel.cellpose_fill.value = "none"
        panel.cellpose_fill.value = "all"
        assert fake_cellpose == [(True, True), (True, False), (True, True)]
        region = panel.region
        npt.assert_array_equal(fake_cellpose.calls[0]["nuclei"], seeds[region])
        npt.assert_array_equal(fake_cellpose.calls[2]["nuclei"], every[region])

    def test_cellpose_model_and_channels_from_the_defaults(self):
        panel = _signals(_names(), defaults={"cellpose_model": "mine",
                                             "cellpose_channels": "0, 2"})
        assert panel.cellpose_model.options == ("cpsam_v2", "mine")
        assert (panel.cellpose_model.value, panel.cellpose_channels.value) == ("mine",
                                                                               "0, 2")
        assert _signals(_names(), defaults={"cellpose_model": "gone"}
                        ).cellpose_model.value == "cpsam_v2"
        assert _signals(_names()).cellpose_channels.continuous_update is False

    def test_cellpose_model_and_channels_run_cellpose_again(self, viewer, fake_cellpose,
                                                            fake_ims, monkeypatch):
        import segmentation_inputs
        names = _names(viewer)
        del names["intensity_channel"]                    # channels need no intensity
        shape = names["binary_mask"].shape
        monkeypatch.setattr(segmentation_inputs, "ims_loader",
                            lambda path: lambda c: _channel(c, shape))
        panel = _signals(names)
        _tick(panel, "cellpose")
        panel.cellpose_channels.value = "0, 1"
        panel.calculate()
        call = fake_cellpose.calls[-1]
        assert sorted(fake_ims) == [0, 1] and len(call["image"]) == 2
        npt.assert_array_equal(call["image"][1],
                               _channel(1, names["binary_mask"][panel.region].shape))
        panel.cellpose_model.value = "mine"
        assert len(fake_cellpose) == 2 and fake_cellpose.calls[-1]["model"] == "mine"
        assert "crop: cellprob" in viewer.layers

    def test_cellpose_on_the_crop_is_scaled_like_the_whole_image(self, fake_cellpose,
                                                                 monkeypatch):
        from normalization import tissue_range
        import segmentation_inputs
        names = _names()
        panel = _signals(names)
        panel.get("cellpose")
        assert fake_cellpose.calls[0]["reference"] == [            # tissue ranges, as F
            tissue_range(names["intensity_channel"])]
        full = {c: _channel(c, names["binary_mask"].shape) for c in (0, 1, 2)}
        monkeypatch.setattr(segmentation_inputs, "ims_loader",
                            lambda path: lambda c: full[c])
        monkeypatch.setattr(wi, "read_ims_box",
                            lambda path, c, region: full[c][region])
        panel.cellpose_channels.value = "0, c1+c2"
        panel.get("cellpose")
        assert fake_cellpose.calls[1]["reference"] == [
            tissue_range(full[0]), tissue_range(full[1].astype(np.float32) + full[2])]

    def test_the_crop_is_cut_from_the_saved_full_volume_output(self, fake_network,
                                                               tmp_path):
        ims = _ims_file(tmp_path)
        names = _names(ims_path=str(ims), inputs={"intensity_channels": "4"})
        panel = _signals(names)
        panel.cellpose_fill.value = "none"
        saved = wi.full_volume_cellpose(panel.cellpose_settings, ims,
                                        names["intensity_channel"], "4",
                                        names["nuclei_labels"],
                                        names["nuclei_labels_full"], SPACING)
        runs = len(fake_network["evals"])
        cellprob, flows = panel.get("cellpose")
        assert len(fake_network["evals"]) == runs                   # no network run
        region = panel.region
        npt.assert_array_equal(cellprob, saved.cellprob[region])
        npt.assert_array_equal(flows, saved.flows[(slice(None),) + region])
        panel.cellpose_fill.value = "all"                  # filled, not saved: on the crop
        panel.get("cellpose")
        assert len(fake_network["evals"]) == runs + 1
        filled = wi.full_volume_cellpose(panel.cellpose_settings, ims,
                                         names["intensity_channel"], "4",
                                         names["nuclei_labels"],
                                         names["nuclei_labels_full"], SPACING)
        filled.save()
        fresh = _signals(names)                            # filled and saved: cut
        fresh.cellpose_fill.value = "all"
        cellprob, _ = fresh.get("cellpose")
        assert len(fake_network["evals"]) == runs + 2
        npt.assert_array_equal(cellprob, filled.cellprob[region])

    def test_anisotropy_runs_cellpose_again(self, viewer, fake_cellpose):
        panel = _signals(_names(viewer))
        _tick(panel, "cellpose")
        panel.calculate()
        panel.cellpose_anisotropy.value = True
        assert [c["anisotropy"] for c in fake_cellpose.calls] == [None, 4.0]

    def test_edges_wait_for_the_first_calculation(self, viewer, fake_ims):
        panel = _signals(_names(viewer))
        _tick(panel, "edges")
        panel.edge_channels.value = (0,)
        panel.edge_sigma.value = 2.0
        assert fake_ims == [] and "crop: edges" not in viewer.layers

    def test_cellpose_shows_probability_and_flows(self, viewer, fake_cellpose):
        panel = _signals(_names(viewer))
        _tick(panel, "cellpose")
        panel.calculate()
        cellprob, flows = panel.get("cellpose")
        npt.assert_allclose(viewer.layers["crop: cellprob"].data, cellprob)
        npt.assert_allclose(viewer.layers["crop: flows"].data,
                            np.sqrt(flows[-2] ** 2 + flows[-1] ** 2), atol=1e-6)

    def test_edges_need_channels(self, viewer):
        panel = _signals(_names(viewer))
        _tick(panel, "edges")
        panel.calculate()
        assert "crop: edges" not in viewer.layers and "edge channels" in panel.status.value
        with pytest.raises(ValueError, match="edge channels"):
            panel.get("edges")

    def test_a_new_cell_mask_is_picked_up(self):
        names = _names()
        panel = _signals(names)
        first = panel.get("membrane")
        names["membrane_channel"] = names["membrane_channel"] * 0.5      # mask re-run
        npt.assert_allclose(panel.get("membrane"), first * 0.5)

    def test_the_crop_comes_from_the_box(self, viewer):
        names = _names(viewer)
        viewer.add_image(names["intensity_norm"], scale=SPACING)
        box = wi.CropBox(viewer, (12, 40, 50), SPACING, size=(4, 10, 10))
        names["crop_box"] = box
        panel = _signals(names)
        _tick(panel, "cytoplasm")
        panel.calculate()
        assert panel.region == box.region()
        box.layer.data = [np.array([[0, 0], [0, 20], [20, 20], [20, 0]], float)]
        assert "moved" in panel.status.value
        assert panel.get("cytoplasm").shape == names["intensity_norm"][box.region()].shape


# -- watershed settings and the preview --------------------------------------
class TestWatershedSettings:
    def _panels(self, viewer=None, defaults=None, **extra):
        """Own level and direction off unless asked: the preview is then the
        plain loop-free flood the tests compare with."""
        names = _names(viewer, **extra)
        signals = _signals(names)
        base = defaults or {"signal": "membrane", "weight": 0.7, "landscape": "combined",
                            "dist_weight": 0.3}
        settings = wi.WatershedSettings(signals, defaults={
            "rule_own_level": False, "rule_direction": False,
            "rule_follow_flows": False, **base})
        return names, signals, settings

    def test_settings_for_the_full_volume_cells(self):
        _, signals, panel = self._panels()
        s = panel.settings
        assert set(s) == {"signal", "weight", "mode", "landscape", "dist_weight",
                          "threshold", "other_nuclei", "edge_channels", "edge_sigma",
                          "edge_fill", "cellpose_fill", "cellpose_anisotropy",
                          "cellpose_model", "cellpose_channels", "no_loops",
                          "hold_nucleus", "own_level", "own_fraction", "direction",
                          "direction_strength", "follow_flows"}
        assert s["other_nuclei"].value == "compete" and s["threshold"].value == 0.0
        assert s["cellpose_model"] is signals.cellpose_model
        assert s["cellpose_channels"] is signals.cellpose_channels
        assert s["cellpose_anisotropy"] is signals.cellpose_anisotropy
        assert s["edge_fill"] is signals.edge_fill
        assert s["cellpose_fill"] is signals.cellpose_fill
        assert s["mode"] is signals.mode and s["edge_channels"] is signals.edge_channels
        assert (s["signal"].value, s["weight"].value) == ("membrane", 0.7)

    def test_landscape_layer_follows_the_settings(self, viewer):
        names, signals, panel = self._panels(viewer)
        _tick(signals, "membrane")
        signals.calculate()
        region = signals.region
        d = signals.get("distance")
        layer = viewer.layers["crop: landscape"]
        npt.assert_allclose(layer.data, -0.3 * d - 0.7 * names["membrane_channel"][region],
                            atol=1e-6)
        panel.weight.value = 0.2
        npt.assert_allclose(layer.data, -0.8 * d - 0.2 * names["membrane_channel"][region],
                            atol=1e-6)
        panel.signal.value = "edges"                      # not calculated: not computed
        assert "Preview" in panel.status.value

    def test_preview_floods_the_crop(self, viewer):
        names, signals, panel = self._panels(viewer)
        labels = panel.preview()
        region = signals.region
        crop_mask = names["binary_mask"][region]
        crop_seeds = names["seed_labels"][region]
        expected = wi.flood(signals.landscape("membrane", 0.7), crop_seeds,
                            crop_mask | (crop_seeds > 0), "3d")
        npt.assert_array_equal(labels, expected)
        npt.assert_array_equal(viewer.layers["crop: preview"].data, expected)
        assert "membrane" in panel.history.value and "cells" in panel.history.value

    def test_landscape_follows_the_edge_smoothing(self, viewer, fake_ims):
        names, signals, panel = self._panels(viewer)
        signals.edge_channels.value = (0, 1)
        _tick(signals, "edges")
        signals.calculate()
        panel.signal.value = "edges"
        signals.edge_sigma.value = 2.0
        d = signals.get("distance")
        npt.assert_allclose(viewer.layers["crop: landscape"].data,
                            -0.3 * d - 0.7 * _expected_edges(names, signals.region,
                                                             (0, 1), 2.0), atol=1e-5)

    def test_go_back_and_preview_another_signal(self, viewer):
        names, signals, panel = self._panels(viewer)
        _tick(signals, "distance")
        signals.calculate()
        panel.preview()
        panel.signal.value = "cytoplasm"                  # not ticked above
        panel.preview()
        assert signals.ready("cytoplasm")
        history = panel.history.value
        assert history.index("cytoplasm") < history.index("membrane")   # newest first

    def test_cellpose_blends_the_3d_distance_in_both_modes(self, fake_cellpose):
        names, signals, panel = self._panels()
        signals.mode.value = "2d"
        region = signals.region
        distance = wi.normalised_distance(names["binary_mask"], names["seed_labels"],
                                          "3d", SPACING)[region]
        cellprob, flows = signals.get("cellpose")
        npt.assert_allclose(
            signals.landscape("cellpose", 0.5, "combined", 0.3),
            wi.cellpose_landscape(cellprob, flows, distance, "combined", 0.5, 0.3),
            atol=1e-6)

    def test_other_nuclei_compete_are_flooded_around_or_ignored(self, viewer):
        mask, seeds, rivals, _ = _rivals()
        names, signals, panel = self._panels(viewer, all_seed_labels=rivals)
        region = signals.region
        landscape = signals.landscape("membrane", 0.7)
        mask, seeds, rivals = mask[region], seeds[region], rivals[region]
        area = mask | (rivals > 0)                       # they compete: the class is kept
        npt.assert_array_equal(panel.preview(), wi.flood(landscape, rivals, area, "3d",
                                                         keep=[1, 2, 3]))
        panel.other_nuclei.value = "around"              # the selected class alone,
        npt.assert_array_equal(panel.preview(), wi.flood(   # around nucleus 4
            landscape, seeds, (mask & (rivals != 4)) | (seeds > 0), "3d"))
        assert "around other nuclei" in panel._previews[0]
        npt.assert_array_equal(viewer.layers["crop: cell area"].data,
                               (mask & (rivals != 4)) | (seeds > 0))
        panel.other_nuclei.value = "ignore"              # as if nucleus 4 were not there
        npt.assert_array_equal(panel.preview(), wi.flood(
            landscape, seeds, mask | (seeds > 0), "3d"))
        assert "other nuclei ignored" in panel._previews[0]

    def test_the_applied_tissue_mask_cuts_the_crop(self, viewer):
        tissue = np.zeros(_volume()[0].shape, np.uint8)
        tissue[:, :20] = 1
        panel_e = type("Panel", (), {"applied_mask": None})()
        names, signals, panel = self._panels(viewer, tissue_panel=panel_e)
        region = signals.region
        free = panel.preview()
        panel_e.applied_mask = tissue                    # Apply in the tissue mask cell
        cut = panel.preview()
        npt.assert_array_equal(cut, wi.flood(
            signals.landscape("membrane", 0.7), names["seed_labels"][region],
            (names["binary_mask"][region] | (names["seed_labels"][region] > 0))
            & (tissue[region] > 0), "3d", keep=[1, 2, 3]))
        assert free[:, 20:].any() and not cut[:, 20:].any()
        assert "tissue mask" in panel._previews[0] and "tissue mask" not in panel._previews[1]

    def test_the_crop_preview_follows_the_applied_tissue_mask(self, viewer):
        class TissuePanel:                               # the tissue mask cell's panel
            def __init__(self):
                self.applied_mask, self.listeners = None, []

            def on_change(self, callback):
                self.listeners.append(callback)

            def apply(self, mask):
                self.applied_mask = mask
                for callback in self.listeners:
                    callback()

        tissue_panel = TissuePanel()
        tissue = np.zeros(_volume()[0].shape, np.uint8)
        tissue[:, :20] = 1
        tissue_panel.apply(tissue)                       # before any preview: nothing
        names, signals, panel = self._panels(viewer, tissue_panel=tissue_panel)
        assert panel._previews == []
        panel.preview()
        tissue[:, :] = 0
        tissue[:, :12] = 1
        tissue_panel.apply(tissue.copy())                # a setting changed: preview again
        assert len(panel._previews) == 2 and len(tissue_panel.listeners) == 1
        preview = viewer.layers["crop: preview"].data
        assert preview.any() and not preview[tissue[signals.region] == 0].any()
        panel.preview()                                  # followed once, not twice
        assert len(tissue_panel.listeners) == 1

    @pytest.mark.parametrize("saved, choice", [({"compete": True}, "compete"),
                                               ({"compete": False}, "ignore"),
                                               ({"other_nuclei": "around"}, "around"),
                                               ({}, "compete")])
    def test_the_saved_choice_for_the_other_nuclei(self, saved, choice):
        _, _, panel = self._panels(defaults={"signal": "membrane", **saved})
        assert panel.other_nuclei.value == choice

    def _cellpose_panels(self, viewer=None, landscape="cellprob", **extra):
        names, signals, panel = self._panels(viewer, defaults={
            "signal": "cellpose", "weight": 0.25, "landscape": landscape,
            "dist_weight": 0.0, "thresholds": {"cellpose": 0.5}}, **extra)
        return names, signals, panel

    def test_the_cellpose_watershed_stays_in_the_cell_area(self, fake_cellpose):
        names, signals, panel = self._cellpose_panels()
        region = signals.region
        cellprob, _ = signals.get("cellpose")
        labels = panel.preview()
        npt.assert_array_equal(labels, wi.flood(
            signals.landscape("cellpose", 0.25, "cellprob", 0.0), names["seed_labels"][region],
            wi.cell_area(names["binary_mask"][region], names["seed_labels"][region],
                         cellprob, 0.5), "3d", keep=[1, 2, 3]))
        seeds = names["seed_labels"][region] > 0
        assert labels.any() and not labels[(cellprob < 0.5) & ~seeds].any()

    def test_the_area_holds_the_nucleus_of_every_seed(self):
        mask, seeds, _, _ = _volume()
        nuclei = ndimage.grey_dilation(seeds, size=(1, 5, 5))   # larger than the seeds
        names, signals, panel = self._panels(nuclei_labels_full=nuclei,
                                             binary_mask=mask & (nuclei == 0))
        _, area, _ = panel._flood_setup()
        assert area[nuclei[signals.region] > 0].all()

    def test_the_threshold_applies_to_the_selected_signal(self):
        names, signals, panel = self._panels()
        panel.threshold.value = 0.4
        region = signals.region
        markers = names["all_seed_labels"][region]
        area = wi.cell_area(names["binary_mask"][region], markers,
                            names["membrane_channel"][region], 0.4)
        npt.assert_array_equal(panel.preview(), wi.flood(
            signals.landscape("membrane", 0.7), markers, area, "3d", keep=[1, 2, 3]))
        assert area.sum() < names["binary_mask"][region].sum()
        assert "membrane >= 0.40" in panel.history.value

    def test_the_threshold_slider_follows_the_signal(self):
        _, _, panel = self._panels(defaults={
            "signal": "membrane", "thresholds": {"cellpose": -1.0, "membrane": 0.3}})
        slider = panel.threshold
        state = lambda: (slider.min, slider.max, slider.value)
        assert state() == (0.0, 1.0, 0.3) and "Membrane" in slider.description
        panel.signal.value = "cellpose"
        assert state() == (-6.0, 6.0, -1.0) and "Cell probability" in slider.description
        slider.value = -2.0
        panel.signal.value = "cytoplasm"
        assert state() == (0.0, 1.0, 0.0)
        panel.signal.value = "cellpose"
        assert slider.value == -2.0                      # each signal keeps its own
        panel.signal.value = "distance"
        assert slider.disabled

    def test_the_cell_area_layer_follows_the_threshold(self, viewer, fake_cellpose):
        names, signals, panel = self._cellpose_panels(viewer)
        _tick(signals, "cellpose")
        signals.calculate()
        cellprob, _ = signals.get("cellpose")
        region = signals.region
        area = lambda signal, t: wi.cell_area(
            names["binary_mask"][region], names["all_seed_labels"][region], signal, t)
        layer = viewer.layers["crop: cell area"]
        npt.assert_array_equal(layer.data, area(cellprob, 0.5))
        panel.threshold.value = -1.0
        npt.assert_array_equal(layer.data, area(cellprob, -1.0))
        panel.signal.value = "membrane"
        panel.threshold.value = 0.4
        npt.assert_array_equal(layer.data, area(names["membrane_channel"][region], 0.4))

    def test_moving_the_threshold_updates_the_preview(self, viewer):
        names, signals, panel = self._panels(viewer)
        panel.threshold.value = 0.2                      # no preview yet: none runs
        assert not panel._previews
        panel.preview()
        panel.threshold.value = 0.5
        assert len(panel._previews) == 2 and "membrane >= 0.50" in panel._previews[0]
        region = signals.region
        markers = names["all_seed_labels"][region]
        npt.assert_array_equal(viewer.layers["crop: preview"].data, wi.flood(
            signals.landscape("membrane", 0.7), markers,
            wi.cell_area(names["binary_mask"][region], markers,
                         names["membrane_channel"][region], 0.5), "3d", keep=[1, 2, 3]))

    def test_options_that_do_not_apply_are_greyed(self):
        _, _, panel = self._cellpose_panels(landscape="cellprob")
        state = lambda: {w: not getattr(panel, w).disabled for w in (
            "weight", "dist_weight", "threshold", "other_nuclei")}
        assert state() == {"weight": False, "dist_weight": True, "threshold": True,
                           "other_nuclei": True}
        panel.landscape.value = "combined"
        assert state()["weight"] is True
        panel.signal.value = "membrane"
        assert state() == {"weight": True, "dist_weight": False, "threshold": True,
                           "other_nuclei": True}
        panel.signal.value = "distance"
        assert state() == {"weight": False, "dist_weight": False, "threshold": False,
                           "other_nuclei": True}

    @pytest.mark.parametrize("saved", ["cells", "gradient"])
    def test_an_old_saved_landscape_and_threshold_carry_over(self, saved):
        _, _, panel = self._panels(defaults={"signal": "cellpose", "landscape": saved,
                                             "cellprob_threshold": -1.0})
        assert panel.landscape.value == "combined" and panel.threshold.value == -1.0

    def test_set_as_default_saves_signals_and_settings(self, tmp_path):
        path = tmp_path / "watershed_defaults.json"
        names = _names()
        signals = _signals(names)
        signals.edge_channels.value = (1,)
        signals.cellpose_fill.value = "all"
        signals.cellpose_anisotropy.value = True
        signals.cellpose_model.value = "mine"
        signals.cellpose_channels.value = "0, 1"
        panel = wi.WatershedSettings(signals, defaults={}, defaults_path=path)
        panel.signal.value = "cellpose"
        panel.threshold.value = -0.5
        panel.signal.value = "edges"
        panel.threshold.value = 0.25
        panel.other_nuclei.value = "around"
        panel.save_defaults()
        saved = json.loads(path.read_text())
        assert saved["signal"] == "edges" and saved["mode"] == "3d"
        assert saved["thresholds"]["cellpose"] == -0.5
        assert saved["thresholds"]["edges"] == 0.25 and saved["other_nuclei"] == "around"
        assert "compete" not in saved
        assert saved["edge_channels"] == ["c1"] and saved["edge_channel_ids"] == [1]
        assert saved["edge_fill_holes"] is True and saved["cellpose_fill"] == "all"
        assert saved["cellpose_anisotropy"] is True
        assert (saved["cellpose_model"], saved["cellpose_channels"]) == ("mine", "0, 1")
        assert wi.load_defaults(path) == saved
        assert wi.load_defaults(tmp_path / "missing.json") == {}


# -- the crop, dragged in napari ---------------------------------------------
class TestCropBox:
    """A rectangle on every slice; the crop's Z follows the plane in view
    when the rectangle is placed."""

    @pytest.fixture
    def box(self, viewer):
        viewer.add_image(np.zeros((12, 400, 600), np.uint8), scale=SPACING)  # the data
        viewer.dims.set_point(0, 6 * SPACING[0])
        return wi.CropBox(viewer, (12, 400, 600), SPACING, size=(8, 100, 200))

    @staticmethod
    def _drag(box, plane, corners=((10, 20), (10, 120.4), (60.6, 120.4), (60.6, 20))):
        box.viewer.dims.set_point(0, plane * SPACING[0])
        box.layer.data = [np.array(corners, float)]

    def test_starts_in_the_middle(self, box):
        assert box.bounds() == (2, 10, 150, 250, 200, 400)
        assert box.layer.ndim == 2                                # on every slice
        npt.assert_allclose(box.layer.scale, SPACING[1:])
        assert "Z 2-10" in box.label and box.layer.text.values[0] == box.label

    def test_dragging_centres_z_on_the_plane_in_view(self, box):
        self._drag(box, 6)
        assert box.bounds() == (2, 10, 10, 61, 20, 121)
        assert box.region() == (slice(2, 10), slice(10, 61), slice(20, 121))
        self._drag(box, 1)
        assert box.bounds()[:2] == (0, 8)                         # depth kept at the edge
        self._drag(box, 11)
        assert box.bounds()[:2] == (4, 12)
        assert "Z 4-12" in box.label

    def test_browsing_keeps_the_crop_and_greys_it_outside(self, box):
        box.viewer.dims.set_point(0, 11 * SPACING[0])
        assert box.bounds()[:2] == (2, 10)
        npt.assert_allclose(box.layer.edge_color[0], GREY, atol=0.01)
        box.viewer.dims.set_point(0, 4 * SPACING[0])
        npt.assert_allclose(box.layer.edge_color[0], YELLOW, atol=0.01)

    def test_a_new_rectangle_replaces_the_old_one(self, box):
        box.layer.add_rectangles([np.array([[0, 0], [30, 40]], float)])
        assert len(box.layer.data) == 1
        assert box.bounds()[2:] == (0, 30, 0, 40)

    def test_tells_when_it_moves(self, box):
        moves = []
        box.on_change(lambda: moves.append(box.bounds()))
        self._drag(box, 6)
        assert moves == [(2, 10, 10, 61, 20, 121)]

    def test_no_rectangle(self, box):
        box.layer.data = []
        with pytest.raises(ValueError, match="rectangle"):
            box.bounds()


# -- rules of the flood, each a tick box ----------------------------------
def test_nucleus_axes_lie_in_xy():
    nuclei = np.zeros((4, 30, 40), np.int32)
    nuclei[1:3, 10:14, 5:25] = 1                          # long along x
    nuclei[1:3, 20:26, 30:36] = 2                         # square
    centre, axis, elongation = wi.nucleus_axes(nuclei, SPACING)
    npt.assert_allclose(centre[1], [11.5 * 0.5, 14.5 * 0.5])
    assert abs(axis[1, 1]) > 0.99 and 0.7 < elongation[1] < 0.9
    assert elongation[2] < 0.05 and len(elongation) == 3
    assert elongation[0] == -1                            # no nucleus: no reach rule


def test_the_own_level_is_the_signal_around_the_nucleus():
    nuclei = np.zeros((6, 30, 30), np.int32)
    nuclei[2:4, 10:16, 10:16] = 5
    signal = np.full(nuclei.shape, 0.1, np.float32)
    signal[nuclei > 0] = 0.05                              # dim inside, as Cellpose has it
    near = ndimage.maximum_filter(nuclei, size=(3, 9, 9)) > 0   # 2 um: a plane, 4 rows
    signal[near & (nuclei == 0)] = 0.8
    levels = wi.own_levels(signal, np.ones(nuclei.shape, bool), nuclei, SPACING)
    assert levels[5] == pytest.approx(0.8) and np.isnan(levels[1])


def test_flood_rules_from_the_ticked_rules():
    nuclei = np.zeros((6, 30, 40), np.int32)
    nuclei[2:4, 10:14, 5:25] = 5
    cellprob = np.full(nuclei.shape, -3.0, np.float32)
    near = ndimage.maximum_filter(nuclei, size=(3, 9, 9)) > 0
    cellprob[near & (nuclei == 0)] = 2.0
    area = cellprob >= -1.0
    rules = wi.flood_rules(cellprob, "cellpose", -1.0, area, nuclei, nuclei, SPACING,
                           own_fraction=0.5, direction=1.0)
    npt.assert_allclose(rules.signal, 1 / (1 + np.exp(-cellprob)), rtol=1e-6)
    sigmoid_2 = 1 / (1 + np.exp(-2.0))
    assert rules.floor[5] == pytest.approx(0.5 * sigmoid_2)    # above the threshold
    assert rules.floor[1] == pytest.approx(1 / (1 + np.exp(1.0)))   # the threshold
    npt.assert_array_equal(rules.own, nuclei)
    assert rules.strength == 1.0 and rules.elongation[5] > 0.7
    alone = wi.flood_rules(cellprob, "cellpose", -1.0, area, nuclei, nuclei, SPACING,
                           direction=1.0)                     # floor: the threshold
    assert alone.floor[5] == pytest.approx(1 / (1 + np.exp(1.0)))
    assert wi.flood_rules(cellprob, "cellpose", -1.0, area, nuclei, nuclei,
                          SPACING) is None                    # all off
    distance = wi.flood_rules(None, "distance", 0.0, area, nuclei, nuclei, SPACING,
                              own_fraction=0.5, direction=1.0)
    assert distance.signal is None and distance.strength == 1.0   # order only


@pytest.mark.parametrize("mode", ["3d", "2d"])
def test_the_flood_passes_the_rules_and_the_loop_switch_on(mode):
    shape = (3, 9, 30)
    signal = np.full(shape, 0.9, np.float32)
    signal[..., 10:13] = 0.3                               # a dim gap
    nucleus = np.zeros(shape, np.int32)
    nucleus[:, 3:6, 2:5] = 1
    landscape = (1.0 - signal).astype(np.float32)
    mask = np.ones(shape, bool)
    rules = wi.flood_rules(signal, "cytoplasm", 0.2, mask, nucleus, nucleus, SPACING,
                           own_fraction=0.5)
    held = wi.flood(landscape, nucleus, mask, mode, rules=rules)
    free = wi.flood(landscape, nucleus, mask, mode, loop_free=False)
    assert not (held[..., 10:] == 1).any() and (free[..., 20:] == 1).all()


def test_cell_holds_its_nucleus_is_a_switch():
    mask, seeds, rivals, _ = _rivals()
    signal = np.zeros(mask.shape, np.float32)             # the signal leaves the nuclei out
    _, held, _ = wi.flood_setup("ignore", mask, seeds, rivals, signal, 0.5, nuclei=rivals)
    _, alone, _ = wi.flood_setup("ignore", mask, seeds, rivals, signal, 0.5, nuclei=rivals,
                                 hold_nucleus=False)
    npt.assert_array_equal(held, (seeds > 0) | np.isin(rivals, [1, 2, 3]))
    npt.assert_array_equal(alone, seeds > 0)


class TestRulesInThePanel:
    def _panels(self, viewer=None, defaults=None):
        names = _names(viewer)
        signals = _signals(names)
        return names, signals, wi.WatershedSettings(signals, defaults=defaults)

    def test_rules_are_tick_boxes_ticked_by_default(self):
        _, _, panel = self._panels(defaults={"signal": "membrane"})
        s = panel.settings
        assert all(s[k].value for k in ("no_loops", "hold_nucleus", "own_level",
                                         "direction", "follow_flows"))
        assert s["follow_flows"].disabled                     # Cellpose only
        for name in ("no_loops", "hold_nucleus", "own_level", "direction",
                     "follow_flows"):                         # each says what it does
            assert len(panel.rule_notes[name].value) > 40
        assert (s["own_fraction"].value, s["direction_strength"].value) == (0.5, 0.5)
        s["own_level"].value = False
        assert s["own_fraction"].disabled and not s["direction_strength"].disabled

    def test_the_preview_floods_by_the_ticked_rules(self, viewer):
        names, signals, panel = self._panels(viewer, defaults={
            "signal": "membrane", "weight": 0.7})
        region = signals.region
        landscape = signals.landscape("membrane", 0.7)
        markers, area, keep = panel._flood_setup()
        values = names["membrane_channel"][region]
        rules = wi.flood_rules(values, "membrane", panel.threshold.value, area, markers,
                               names["nuclei_labels_full"][region], SPACING,
                               own_fraction=0.5, direction=0.5)
        npt.assert_array_equal(panel.preview(), wi.flood(landscape, markers, area, "3d",
                                                         keep=keep, rules=rules))
        assert "own level 0.50" in panel._previews[0] and "direction 0.5" in \
            panel._previews[0]
        panel.settings["no_loops"].value = False
        panel.settings["own_level"].value = panel.settings["direction"].value = False
        npt.assert_array_equal(panel.preview(), wi.flood(landscape, markers, area, "3d",
                                                         keep=keep, loop_free=False))

    def test_saved_defaults_keep_the_rules(self, tmp_path):
        _, _, panel = self._panels(defaults={"signal": "membrane"})
        panel.defaults_path = tmp_path / "ws.json"
        panel.settings["direction"].value = False
        panel.settings["own_fraction"].value = 0.7
        panel.save_defaults()
        import json
        saved = json.loads(panel.defaults_path.read_text())
        assert saved["rule_direction"] is False and saved["own_fraction"] == 0.7
        assert saved["rule_no_loops"] and saved["rule_hold_nucleus"]
        assert saved["rule_follow_flows"] is True


def _canyon_cells():
    """A Cellpose cell (rows 4 - 20) whose flows meet in row 16 -- the canyon
    -- its nucleus far from it (rows 5 - 7); below it a cell (rows 21 - 35)
    flowing to row 28, its nucleus there: across the canyon the flows point
    away from the upper nucleus, towards the lower."""
    shape = (1, 36, 60)
    yy = np.indices(shape[1:])[0]
    flows = np.zeros((3,) + shape, np.float32)
    upper = (yy >= 4) & (yy <= 20)
    lower = yy >= 21
    flows[1, 0][upper] = np.sign(16 - yy)[upper]
    flows[1, 0][lower] = np.sign(28 - yy)[lower]
    nuclei = np.zeros(shape, np.int32)
    nuclei[0, 5:8, 26:34], nuclei[0, 26:31, 26:34] = 1, 2
    area = np.zeros(shape, bool)
    area[0, 4:36, 4:56] = True
    return flows, nuclei, area, upper[None] & area, lower[None] & area


def test_flow_basins_are_cellpose_cells_canyons_included():
    flows, _, area, upper, lower = _canyon_cells()
    basins = wi.flow_basins(flows, area)
    assert len(np.unique(basins[upper])) == 1 and len(np.unique(basins[lower])) == 1
    assert basins[upper][0] != basins[lower][0] and not basins[~area].any()


def test_follow_the_flows_keeps_a_cell_whole_across_its_canyon():
    flows, nuclei, area, upper, lower = _canyon_cells()
    signal = np.full(nuclei.shape, 0.9, np.float32)
    rules = wi.flood_rules(signal, "cytoplasm", 0.2, area, nuclei, nuclei, SPACING,
                           flows=flows, follow_flows=True)
    assert rules.follow_flows == wi.FLOW_WEIGHT and rules.signal is None
    landscape = np.zeros(nuclei.shape, np.float32)
    landscape[0, 13:21] = -0.5                            # brighter around the canyon
    cells = wi.flood(landscape, nuclei, area, "3d", rules=rules)
    assert (cells[upper] == 1).mean() > 0.97 and (cells[lower] == 2).mean() > 0.97
    assert wi.flood_rules(signal, "cytoplasm", 0.2, area, nuclei, nuclei, SPACING,
                          follow_flows=True) is None          # no flows: nothing to follow



def test_a_cells_nucleus_is_the_one_under_its_seed():
    nuclei = np.zeros((4, 30, 40), np.int32)
    nuclei[1:3, 2:8, 2:8] = 7                             # under seed 2, labelled otherwise
    nuclei[1:3, 20:26, 30:36] = 2                         # id 2: a nucleus elsewhere
    nuclei[1:3, 12:18, 15:25] = 9                         # two seeds on one nucleus
    seeds = np.zeros(nuclei.shape, np.int32)
    seeds[1:3, 4:6, 4:6] = 2
    seeds[1:3, 13:16, 16:19] = 3                          # covers more of 9 than 4 does
    seeds[1:3, 15:17, 22:24] = 4
    seeds[1:3, 27:29, 2:4] = 5                            # on no nucleus
    cells = wi.cell_nuclei(seeds, nuclei)
    npt.assert_array_equal(cells == 2, nuclei == 7)
    npt.assert_array_equal(cells == 3, (nuclei == 9) & (seeds != 4))
    npt.assert_array_equal(cells == 4, seeds == 4)        # its seed stands in
    npt.assert_array_equal(cells == 5, seeds == 5)
    assert not (cells[nuclei == 2] > 0).any()             # the namesake elsewhere: no
    area = wi.cell_area(np.zeros(nuclei.shape, bool), seeds, nuclei=nuclei)
    npt.assert_array_equal(area, cells > 0)               # 'cell holds its nucleus' alike


def test_no_cell_escapes_the_rules_for_lack_of_a_nucleus():
    # F's split pieces with E's labels: the seed's id names another nucleus far
    # off, the nucleus under it has another id -- it must keep its reach
    shape = (1, 41, 81)
    nuclei = np.zeros(shape, np.int32)
    nuclei[0, 18:23, 8:13] = 1
    nuclei[0, 18:23, 58:63] = 7                           # under seed 2
    nuclei[0, 0:2, 0:2] = 2                               # 'nucleus 2', far away
    seeds = np.zeros(shape, np.int32)
    seeds[0, 19:22, 9:12], seeds[0, 19:22, 59:62] = 1, 2
    signal = np.full(shape, 0.9, np.float32)
    flows = np.zeros((3,) + shape, np.float32)
    area = np.ones(shape, bool)
    rules = wi.flood_rules(signal, "cytoplasm", 0.2, area, seeds, nuclei, (1.0, 1.0, 1.0),
                           own_fraction=0.5, direction=1.0, flows=flows,
                           follow_flows=True)
    assert rules.elongation[2] >= 0
    npt.assert_allclose(rules.centre[2], [20.0, 60.0])
    cells = wi.flood(np.zeros(shape, np.float32), seeds, area, "3d", rules=rules)
    reach = 10.0 * np.log(0.9 / 0.45)                     # signal x exp(-d/10) >= floor
    yy, xx = np.nonzero(cells[0] == 2)
    assert np.hypot(yy - 20, xx - 60).max() <= reach + 2
    assert (cells[0] == 1).sum() == pytest.approx((cells[0] == 2).sum(), rel=0.15)


def test_cellposes_own_dynamics_give_the_basins_on_a_gpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("cellpose.dynamics")
    if not torch.cuda.is_available():
        pytest.skip("no GPU: the basins come from steps along the flows")
    # two round cells, their flows pointing to their centres (as Cellpose's)
    shape = (5, 40, 70)
    zz, yy, xx = np.indices(shape)
    centres = [(2, 20, 18), (2, 20, 52)]
    inside = [np.hypot(yy - c[1], xx - c[2]) < 14 for c in centres]
    flows = np.zeros((3,) + shape, np.float32)
    cellprob = np.full(shape, -6.0, np.float32)
    for cell, (cz, cy, cx) in zip(inside, centres):
        vector = np.stack([cz - zz, cy - yy, cx - xx]).astype(np.float32)
        norm = np.maximum(np.sqrt((vector ** 2).sum(axis=0)), 1e-6)
        flows[:, cell] = (5 * vector / norm)[:, cell]
        cellprob[cell] = 4.0
    basins = wi.flow_basins(flows, cellprob >= 0, cellprob, 0.0)
    labels = [np.unique(basins[cell]) for cell in inside]
    assert all(len(l) == 1 and l[0] > 0 for l in labels) and labels[0][0] != labels[1][0]
