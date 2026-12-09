"""Notebook C (deconvolution): its cells compile and follow the house
standard; the export's names in src/deconv/io.py."""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
NOTEBOOK = ROOT / "notebooks" / "morphisto" / "C_deconvolution.ipynb"


def _cells(kind):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == kind]


def test_cells_compile_and_follow_the_standard():
    code = _cells("code")
    for cell in code:
        tree = ast.parse(cell)
        # inside a function dir() lists the function's own names only
        assert not [fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
                    for node in ast.walk(fn) if isinstance(node, ast.Call)
                    and getattr(node.func, "id", None) == "dir" and not node.args]
    text = "\n".join(code)
    for call in ("init('C')", "import morphisto_io as mio", "mw.file_row(",
                 'mio.Remembered("C_deconvolution"', "inputs.fill()", "inputs.save()",
                 'mio.open_results("C_deconvolution"', "params.slab_overlap_px = w_slab_overlap.value",
                 'mio.results_dir() / "plots"', "mio.ExportPanel(", "deconv_io.export_paths(",
                 "deconv_io.export_name(", "deconv_io.write_deconv_ims(", "deconv_io.ims_export_paths(",
                 'state["source"] = {"path": path, "channel": ch_idx, "level": w_level.value}',
                 '"source": dict(state.get("source") or {}),',
                 'state["run_settings"]',
                 "os._exit(0)"):
        assert call in text, call
    for gone in ("tkinter", "_browse_file", "_browse_directory", "#peritoneum",
                 "render_html_report", "print('Ready')", '"morphisto" / "C_deconvolution"',
                 '"results" / "deconvolution"'):
        assert gone not in text, gone
    export = next(c for c in code if "mio.ExportPanel(" in c)
    assert 'with_suffix(".json")' not in export        # save_tiff writes the sidecar


def test_the_notebook_look():
    markdown = _cells("markdown")
    assert "DECONVOLUTION" in markdown[0] and "border-radius:8px" in markdown[0]
    assert markdown[1].startswith("**Reads**") and "C_deconvolution/" in markdown[1]
    headings = [l for cell in markdown for l in cell.splitlines() if l.startswith("#")]
    parts = [re.sub(r"<[^>]+>", "", h)[3:] for h in headings if h.startswith("## ")]
    assert parts == ["1. LOAD DATA", "2. MICROSCOPE PARAMETERS & PSF",
                     "3. BACKGROUND ESTIMATION", "4. DECONVOLUTION", "5. EXPORT", "FINISH"]
    assert all(h.startswith("### ") for h in headings if "border-radius:4px" in h)


def test_export_names_and_the_sidecar(tmp_path):
    from deconv import io as deconv_io
    assert deconv_io.export_name("D:/x/stack.ims", "DAPI 1/2") == "stack_DAPI_1_2_deconv"
    assert deconv_io.export_name("D:/x/stack.ims", "") == "stack_deconv"
    assert deconv_io.export_name("", "DAPI") == "deconvolved"
    assert deconv_io.export_name("D:/x/stack.ims", "DAPI", " mine ") == "mine"
    paths = deconv_io.export_paths(tmp_path, "stack_deconv", "v2")
    assert {k: p.name for k, p in paths.items()} == {"tiff": "stack_deconv_v2.tif",
                                                     "sidecar": "stack_deconv_v2.json"}
    deconv_io.save_tiff(np.ones((2, 4, 4), np.uint16), paths["tiff"],
                        deconv_io.VoxelSize(1.0, 0.5, 0.5), provenance={"na": 1.3})
    assert json.loads(paths["sidecar"].read_text(encoding="utf-8")) == {"na": 1.3}


def test_the_export_cell_writes_the_ims(tmp_path, monkeypatch):
    """The EXPORT cell itself: .ims by default, a second channel into the same
    file, a crop refused with a message, TIFF on choice."""
    import ipywidgets as widgets
    import morphisto_io as mio
    import morphisto_widgets as mw
    from deconv import io as deconv_io
    from deconv.utils import to_uint16
    from ims_writer import read_geometry, write_ims

    src = tmp_path / "stack.ims"
    vol = np.random.default_rng(0).integers(0, 3000, (3, 4, 24, 32)).astype(np.uint16)
    write_ims(src, vol, voxel_um=[2.0, 0.5, 0.5], channel_names=["DAPI", "CD45", "MHCII"])
    out_dir = tmp_path / "C_deconvolution"
    out_dir.mkdir()
    monkeypatch.setattr(mio, "results_dir", lambda: out_dir)
    monkeypatch.setattr(mio, "record", lambda *a, **k: None)

    def run(channel, result):
        state["result"] = result
        state["run_settings"] = {"input_file": str(src), "channel": ["DAPI", "CD45", "MHCII"][channel],
                                 "source": {"path": str(src), "channel": channel, "level": 0}}

    state = {"voxel_size": deconv_io.VoxelSize(2.0, 0.5, 0.5), "channel_name": "CD45"}
    ns = {"widgets": widgets, "np": np, "time": __import__("time"), "Path": Path, "mw": mw,
          "mio": mio, "deconv_io": deconv_io, "save_tiff": deconv_io.save_tiff,
          "to_uint16": to_uint16, "state": state, "_sty": {}, "_lay": widgets.Layout(),
          "w_file": widgets.Text(str(src)), "display": lambda *a: None}
    exec(next(c for c in _cells("code") if "mio.ExportPanel(" in c), ns)
    panel = ns["export_panel"]

    run(1, vol[1].astype(np.float32) + 5)
    paths = panel.plan()
    assert paths["image"] == out_dir / "stack_deconv.ims"
    assert "Every channel of stack.ims (3), CD45" in ns["w_ims_note"].value
    panel.export()
    out = out_dir / "stack_deconv.ims"
    assert read_geometry(out).channel_names == ["DAPI", "CD45", "MHCII"]

    run(2, vol[2].astype(np.float32) + 9)
    panel.refresh()
    assert "MHCII goes in -- CD45 deconvolved there stays" in ns["w_ims_note"].value
    panel._write("")                                   # = Overwrite in the question
    side = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert list(side["channels"]) == ["1", "2"]
    assert side["channels"]["2"]["channel_index"] == 2

    run(0, vol[0, :2].astype(np.float32))              # a crop
    panel.refresh()
    assert "not the whole image" in panel.files.value

    ns["w_format"].value = "TIFF (this channel)"
    state["channel_name"] = "DAPI"
    assert panel.plan()["tiff"].name == "stack_DAPI_deconv.tif"
    panel.export()
    assert (out_dir / "stack_DAPI_deconv.tif").exists()
