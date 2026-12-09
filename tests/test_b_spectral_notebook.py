"""Notebook B (spectral unmixing): its cells compile and follow the house
standard; the export, the pipeline config, the batch and the channel
separation in src/spectral_export.py and src/unmixing.py."""
import ast
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
NOTEBOOK = ROOT / "notebooks" / "morphisto" / "B_spectral_unmixing.ipynb"


def _cells(kind):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == kind]


def _dir_in_functions(cell):
    """Functions of *cell* that ask dir() -- inside a function it lists the
    function's own names only."""
    tree = ast.parse(cell)
    return [fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
            for node in ast.walk(fn) if isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "dir" and not node.args]


def test_cells_compile_and_follow_the_standard():
    code = _cells("code")
    for cell in code:
        compile(cell, "<cell>", "exec")
    text = "\n".join(code)
    for call in ("init('B')", "import morphisto_io as mio", "mw.file_row(",
                 'mio.Remembered("B_spectral_unmixing"', "inputs.fill()", "inputs.save()",
                 'mio.open_results("B_spectral_unmixing"', "spectral_export.latest_pipeline(",
                 "unmixing.run_method(", "unmixing.separation_mask(", "UNMIX_SETTINGS",
                 "SEP_SETTINGS", "spectral_export.run_batch(", "mio.guarded_write(",
                 "mio.ExportPanel(", "spectral_export.export_paths(",
                 "spectral_export.export(", "spectral_export.pipeline_config(",
                 "mw.enable_when(", "os._exit(0)"):
        assert call in text, call
    # a reload would put back the functions without the run record's hooks
    assert not re.search(r"reload\((unmixing|spectral_export|spectral_io)\)", text)
    for gone in ("tkinter", "setup_notebook", "render_html_report", "print('Ready')",
                 'Path.cwd() / "results"'):
        assert gone not in text, gone
    for marker in ("spectral_export.run_batch(", "mio.ExportPanel(", "def _load_config"):
        cell = next(c for c in code if marker in c)
        assert not _dir_in_functions(cell), marker


def test_the_notebook_look():
    markdown = _cells("markdown")
    assert "SPECTRAL UNMIXING" in markdown[0] and "border-radius:8px" in markdown[0]
    assert markdown[1].startswith("**Reads**") and "B_spectral_unmixing/" in markdown[1]
    headings = [l for cell in markdown for l in cell.splitlines() if l.startswith("#")]
    parts = [re.sub(r"<[^>]+>", "", h)[3:] for h in headings if h.startswith("## ")]
    assert parts == ["1. LOAD DATA", "2. CHANNEL NAMES", "3. MIXING MATRIX", "4. UNMIXING",
                     "5. UNMIXING RESULTS", "6. BATCH: FULL VOLUME", "7. EXPORT", "FINISH"]
    assert all(h.startswith("### ") for h in headings if "border-radius:4px" in h)
    assert not any(h.startswith("#### ") for h in headings)


# -- src/spectral_export.py -------------------------------------------------------------

def test_export_paths_keep_the_names(tmp_path):
    import spectral_export as se
    paths = se.export_paths(tmp_path, "s", "", methods=["wNNLS", "NNLS"],
                            export_method="wNNLS", separated=True, matrix=True, config=True,
                            plots=True)
    assert {k: p.name for k, p in paths.items()} == {
        "unmixed wNNLS": "s_unmixed_wNNLS.ome.tiff", "unmixed NNLS": "s_unmixed_NNLS.ome.tiff",
        "separated": "s_unmixed_wNNLS_separated.ome.tiff", "matrix": "s_mixing_matrix.npy",
        "config": "s_pipeline_config.json", "plots": "s_qc_plots"}
    v2 = se.export_paths(tmp_path, "s", "v2", methods=["wNNLS"], matrix=True)
    assert [p.name for p in v2.values()] == ["s_unmixed_wNNLS_v2.ome.tiff",
                                             "s_mixing_matrix_v2.npy"]


def test_pipeline_config_holds_the_runs_settings(tmp_path):
    import spectral_export as se
    sep = {"labels": ("f0", "f1"), "mode": "Ratio (A/B)", "ratio_thresh": 1.5,
           "sam_thresh": 25.0, "smooth_sigma": 2.0, "bright_pctl": 50.0, "min_size": 0}
    cfg = se.pipeline_config("x.ims", 0, ["a", "b"], ["f0", "f1"], "wNNLS", np.eye(2),
                             [1.2, 0.5, 0.5],
                             unmix_settings={"wnnls_offset": 25.0, "tikhonov_alpha": 0.1},
                             separation=sep)
    assert cfg["wnnls_offset"] == 25.0 and cfg["tikhonov_alpha"] == 0.1
    assert cfg["channel_separation"] == {**sep, "labels": ["f0", "f1"]}
    assert "wnnls_offset" not in se.pipeline_config("x.ims", 0, ["a"], ["f0"], "NNLS",
                                                    np.eye(1), [1, 1, 1])

    results = {"wNNLS": np.random.default_rng(0).random((2, 3, 8, 8), dtype=np.float32)}
    paths = se.export_paths(tmp_path, "s", methods=["wNNLS"], export_method="wNNLS",
                            separated=True, matrix=True, config=True)
    clean = np.zeros((3, 8, 8), np.float32)
    se.export(paths, results, ["f0", "f1"], [1.2, 0.5, 0.5],
              separated=("wNNLS", ("f0", "f1"), clean, clean), matrix=np.eye(2), config=cfg)
    assert all(p.is_file() for p in paths.values())
    assert json.loads(paths["config"].read_text(encoding="utf-8"))["wnnls_offset"] == 25.0
    # the newest config of the first folder that has one, and its matrix
    assert se.latest_pipeline([tmp_path / "none", tmp_path]) == (
        str(paths["config"]), str(paths["matrix"]))
    assert se.latest_pipeline([tmp_path / "none"]) == ("", "")


def _ims(path, vol, voxel=True):
    def a(v):
        return np.frombuffer(str(v).encode(), dtype="S1")
    C, Z, Y, X = vol.shape
    with h5py.File(path, "w") as f:
        for c in range(C):
            f.create_group(f"DataSet/ResolutionLevel 0/TimePoint 0/Channel {c}").create_dataset(
                "Data", data=vol[c])
        img = f.create_group("DataSetInfo/Image")
        for key, v in dict(X=X, Y=Y, Z=Z).items():
            img.attrs[key] = a(v)
        if voxel:
            for key, v in dict(ExtMin0=0, ExtMax0=X * 0.5, ExtMin1=0, ExtMax1=Y * 0.5,
                               ExtMin2=0, ExtMax2=Z * 1.2).items():
                img.attrs[key] = a(v)
    return path


def test_inspect_says_where_the_voxel_size_comes_from(tmp_path):
    import spectral_io
    vol = np.ones((2, 4, 8, 8), np.uint16)
    meta = spectral_io.inspect(_ims(tmp_path / "a.ims", vol))
    assert meta["voxel_from_file"] and meta["voxel_um"] == [1.2, 0.5, 0.5]
    meta = spectral_io.inspect(_ims(tmp_path / "b.ims", vol, voxel=False))
    assert not meta["voxel_from_file"] and meta["voxel_um"] == [1.0, 1.0, 1.0]


def test_batch_uses_the_runs_settings(tmp_path, monkeypatch):
    import spectral_export as se
    import unmixing
    seen = {}

    def fake_run(volume, A, method, chunk_z=16, offset=10.0, alpha=0.01):
        seen.update(method=method, offset=offset, alpha=alpha)
        return np.random.default_rng(1).random((2,) + volume.shape[1:], dtype=np.float32)

    monkeypatch.setattr(unmixing, "run_method", fake_run)
    ims = _ims(tmp_path / "s.ims", np.ones((2, 4, 8, 8), np.uint16) * 100)
    sep = {"labels": ["f0", "f1"], "mode": "Ratio (A/B)", "ratio_thresh": 1.0,
           "smooth_sigma": 0.0, "bright_pctl": 10.0, "min_size": 0}
    paths = se.export_paths(tmp_path, "s", "batch", methods=["wNNLS"], export_method="wNNLS",
                            separated=True)
    written = se.run_batch(ims, paths, np.eye(2), "wNNLS", ["f0", "f1"],
                           unmix_settings={"wnnls_offset": 25.0, "tikhonov_alpha": 0.1},
                           separation=sep)
    assert seen == {"method": "wNNLS", "offset": 25.0, "alpha": 0.1}
    assert set(written) == {"unmixed wNNLS", "separated"}
    assert all(p.is_file() for p in written.values())


# -- src/unmixing.py ----------------------------------------------------------------------

def test_run_method_looks_the_runners_up_when_called(monkeypatch):
    import unmixing
    calls = []
    monkeypatch.setattr(unmixing, "run_nnls_weighted",
                        lambda v, A, chunk_z, offset: calls.append(("wNNLS", offset)) or 1)
    monkeypatch.setattr(unmixing, "run_tikhonov",
                        lambda v, A, chunk_z, alpha: calls.append(("Tikhonov", alpha)) or 2)
    monkeypatch.setattr(unmixing, "run_lstsq",
                        lambda v, A, chunk_z: calls.append(("LstSq", None)) or 3)
    monkeypatch.setattr(unmixing, "run_nmf",
                        lambda v, A, chunk_z: calls.append(("NMF", None)) or (4, "model"))
    assert [unmixing.run_method(None, None, m, offset=25.0, alpha=0.1)
            for m in ("wNNLS", "Tikhonov", "LstSq", "NMF")] == [1, 2, 3, 4]
    assert calls == [("wNNLS", 25.0), ("Tikhonov", 0.1), ("LstSq", None), ("NMF", None)]


def _mask_as_the_cell_did(ch_a, ch_b, mode, ratio_thresh, sam_thresh, smooth_sigma,
                          bright_pctl, min_size):
    """The channel separation as notebook B computed it in its cell."""
    from scipy.ndimage import gaussian_filter
    from skimage.morphology import remove_small_objects
    ch_a, ch_b = ch_a.astype(np.float32), ch_b.astype(np.float32)
    if smooth_sigma > 0:
        ch_a_s, ch_b_s = (gaussian_filter(ch_a, sigma=smooth_sigma),
                          gaussian_filter(ch_b, sigma=smooth_sigma))
    else:
        ch_a_s, ch_b_s = ch_a, ch_b
    if "Ratio" in mode:
        a_mask = ch_a_s / (ch_b_s + 1e-6) > ratio_thresh
    else:
        _vn = np.sqrt(ch_a_s ** 2 + ch_b_s ** 2) + 1e-10
        a_mask = np.degrees(np.arccos(np.clip(ch_a_s / _vn, -1, 1))) < sam_thresh
    _sum = ch_a_s + ch_b_s
    _floor = np.percentile(_sum[_sum > 0], bright_pctl) if (_sum > 0).any() else 0
    a_mask = a_mask & (_sum > _floor)
    if min_size > 0:
        for z in range(a_mask.shape[0]):
            a_mask[z] = remove_small_objects(a_mask[z], min_size=min_size)
    return a_mask


def test_separation_mask_is_the_cells():
    import unmixing
    rng = np.random.default_rng(3)
    ch_a, ch_b = rng.random((2, 4, 32, 32)) * 100
    for mode in ("Ratio (A/B)", "SAM (angle to A)"):
        for sigma, min_size in ((0.0, 0), (2.0, 20)):
            kw = dict(mode=mode, ratio_thresh=1.2, sam_thresh=30.0, smooth_sigma=sigma,
                      bright_pctl=40.0, min_size=min_size)
            mask, score, bright = unmixing.separation_mask(ch_a, ch_b, **kw)
            assert np.array_equal(mask, _mask_as_the_cell_did(ch_a, ch_b, **kw)), kw
            assert score.shape == bright.shape == ch_a.shape
