"""Notebook I (cytometry analysis): its cells compile, call the modules
(no functions of their own) and carry the notebook's look."""
import json
import re
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "morphisto" / "I_cytometry_analysis.ipynb"


def _cells(kind):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == kind]


def test_cells_compile_and_call_the_modules():
    code = _cells("code")
    for cell in code:
        compile("\n".join(l for l in cell.splitlines()
                          if not l.lstrip().startswith(("%", "!"))), "<cell>", "exec")
    text = "\n".join(code)
    for call in ("init('I')", "segmentation_inputs.latest_inputs(", "title='Nucleus mask'",
                 "object_measures.repair_nuclei(", "object_measures.load_measures(",
                 "object_measures.measure_objects(", "population_table.build_table(",
                 "gating_panel.GatingPanel(", "population_table.export_paths(",
                 "population_table.read_dots_table(", "dots_table=dots_table",
                 "'dots': dots_file"):
        assert call in text, call
    # the house standard: inputs remembered, results folder + run record at the
    # load, the export panel (never replaces a file without asking), the run record
    for call in ("mio.Remembered('I_cytometry_analysis'", "inputs.fill()", "inputs.save()",
                 "mio.open_results('I_cytometry_analysis'", "mio.ExportPanel(",
                 "write=gating_box.export", "os._exit(0)"):
        assert call in text, call
    assert "mio.line(" in text and "'=' * 60" not in text      # aligned status lines
    assert not any(re.search(r"^\s*(def|class) ", cell, re.M) for cell in code)
    gating = next(cell for cell in code if "gating_panel.GatingPanel(" in cell)
    assert "'Nucleus mask'" in gating and "add_to_viewer(area='right')" in gating
    # sessions: the field fills the inputs, the mask box and the box start from it,
    # the export writes one
    for call in ("cytometry_session.link_session_field(", "cytometry_session.read_session(",
                 "cytometry_session.mask_start(", "context=", "gating_box.restore(",
                 "cytometry_session.apply_viewer_state("):
        assert call in text, call


def test_the_notebook_look():
    markdown = _cells("markdown")
    assert "#90e0ef" in markdown[0] and "CYTOMETRY ANALYSIS" in markdown[0]
    headings = [l for cell in markdown for l in cell.splitlines() if l.startswith("#")]
    assert all("<h1" not in h and "<h2" not in h for h in headings)
    assert any(h.startswith("## ") and "1. LOAD DATA" in h for h in headings)
    parts = [h for h in headings if h.startswith("## ")]
    assert "4. EXPORT" in parts[-2] and "FINISH" in parts[-1]
    assert all(h.startswith("### ") for h in headings if "border-radius:4px" in h)
    assert b"\r\n" in NOTEBOOK.read_bytes()                     # CRLF, as G and H
