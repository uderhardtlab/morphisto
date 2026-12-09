"""Notebook G (whole cell segmentation) in the house standard: its cells
compile; the inputs are remembered, every load opens the results folder and
the run record, the export panel never replaces a file without asking, the
parts are numbered and FINISH ends it."""
import json
import re
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "morphisto" / "G_cell_segmentation.ipynb"


def _cells(kind):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == kind]


def test_the_house_standard_calls():
    code = _cells("code")
    for cell in code:
        compile("\n".join(l for l in cell.splitlines()
                          if not l.lstrip().startswith(("%", "!"))), "<cell>", "exec")
    assert "init('G')" in code[0] and "import morphisto_io as mio" in code[0]
    text = "\n".join(code)
    for call in ("mw.file_row(", "mio.Remembered('G_cell_segmentation'", "remembered.fill()",
                 "remembered.save()", "mio.ExportPanel(", "cell_export.CellExport(",
                 "os._exit(0)"):
        assert call in text, call
    # every load opens the results folder: Load data and Resume / Load
    assert text.count("mio.open_results('G_cell_segmentation'") == 2
    # nothing is written into whatever workspace another notebook saved last
    assert "output_dir_for(workspace.get_working_directory()" not in text
    dots = next(cell for cell in code if "dot_panel.DotPanel(" in cell)
    assert "out_dir" in dots
    assert "mio.line(" in text and "'=' * 60" not in text
    for gone in ("tkinter", "filedialog", "sys.modules", "importlib.reload",
                 "Audit.current()", "print('Ready')"):
        assert gone not in text, gone


def test_the_notebook_look():
    markdown = _cells("markdown")
    assert "#c7528c" in markdown[0] and "WHOLE CELL SEGMENTATION" in markdown[0]
    about = markdown[1]
    assert about.startswith("**Reads**") and "**Writes**" in about
    assert "**Environment**" in about and "cellpose_network/" in about
    headings = [l for cell in markdown for l in cell.splitlines() if l.startswith("#")]
    assert all("<h1" not in h and "<h2" not in h for h in headings)
    parts = [re.sub(r"<[^>]+>", "", h[3:]) for h in headings if h.startswith("## ")]
    assert parts == ["1. LOAD DATA", "2. CELL SEGMENTATION", "3. REVIEW",
                     "4. PROTRUSION DOTS", "5. EXTRACT BASIC FEATURES", "6. EXPORT", "FINISH"]
    assert all(h.startswith("### ") for h in headings if "border-radius:4px" in h)
    text = "\n".join(markdown)
    assert "results/cell_classification" not in text and "force_reload" not in text
    assert b"\r\n" in NOTEBOOK.read_bytes()                     # CRLF, as written
