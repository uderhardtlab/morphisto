"""Notebook G's PROTRUSION DOTS section: the Dots box before the features,
its files written by G's export (src/cell_export.py)."""
import inspect
import json
import re
import sys
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "morphisto" / "G_cell_segmentation.ipynb"
sys.path.insert(0, str(NOTEBOOK.parents[2] / "src"))


def _cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [(c["cell_type"], "".join(c["source"]) if isinstance(c["source"], list)
             else c["source"]) for c in nb["cells"]]


def test_g_has_a_dots_section_before_the_features():
    cells = _cells()
    heading = next(i for i, (kind, text) in enumerate(cells)
                   if kind == "markdown" and text.startswith("## ")
                   and "PROTRUSION DOTS" in text.splitlines()[0])
    features = next(i for i, (kind, text) in enumerate(cells)
                    if kind == "markdown" and "EXTRACT BASIC FEATURES" in text)
    assert heading < features
    box = cells[heading + 1][1]
    assert cells[heading + 1][0] == "code"
    assert "dot_panel.DotPanel(" in box and "add_to_viewer(area='right')" in box
    assert "object_measures.channel_keys(" in box
    # after G's Resume / Load path only reload_widgets knows the IMS file
    assert "globals().get('ims_path')" in box and "reload_widgets['ims_file']" in box


def test_g_export_writes_the_dots():
    # the export panel (house standard) with the dots as an option; the
    # writing in src/cell_export.py
    import cell_export

    export = next(text for kind, text in _cells()
                  if kind == "code" and "cell_export.CellExport(" in text)
    assert "mio.ExportPanel(" in export and "options=[export_job.dots]" in export
    check = inspect.getsource(cell_export.CellExport._dots_box)
    assert "box.belongs_to(self.stem, cells.shape)" in check    # never another sample's
    assert "box.model is None" in check
    write = inspect.getsource(cell_export.CellExport.write)
    guard = "self._dots_box(cells) if 'dots' in paths"
    assert guard in write
    after = write[write.index("if box is not None:"):]
    assert "dot_classifier.find_joint_record(" in after and "box.export(" in after
    assert "box.export_note" in after
    assert "record.labels" in after
    assert write.index("features.to_csv(") < write.index("box.export(")


def test_g_cells_compile_and_the_dot_cells_have_no_functions():
    # G's older cells define helpers of their own; the dot cells must not
    for kind, text in _cells():
        if kind == "code":
            compile("\n".join(l for l in text.splitlines()
                              if not l.lstrip().startswith(("%", "!"))), "<cell>", "exec")
    ours = [text for kind, text in _cells()
            if kind == "code" and ("dot_panel.DotPanel(" in text
                                   or "cell_export.CellExport(" in text)]
    assert len(ours) == 2
    assert not any(re.search(r"^\s*(def|class) ", text, re.M) for text in ours)
    assert b"\r\n" in NOTEBOOK.read_bytes()
