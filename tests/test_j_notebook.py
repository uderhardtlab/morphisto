"""Notebook J (comparative analysis): its cells compile, follow the house
standard (inputs, results folder, export, run record) and carry the
notebook's look."""
import json
import re
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "morphisto" / "J_comparative_analysis.ipynb"


def _cells(kind):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == kind]


def test_cells_compile_and_follow_the_standard():
    code = _cells("code")
    for cell in code:
        compile("\n".join(l for l in cell.splitlines()
                          if not l.lstrip().startswith(("%", "!"))), "<cell>", "exec")
    text = "\n".join(code)
    # inputs: Browse rows pre-filled from H and G, remembered; the results
    # folder + run record at the load; the export panel; the run record
    for call in ("init('J')", "morphology_inputs.latest_analysis(", "'G_cell_segmentation'",
                 "mw.file_row(", "mw.latest_file(", "mw.multi_file_row(",
                 "mio.Remembered('J_comparative_analysis'", "inputs.fill()", "inputs.save()",
                 "mio.open_results('J_comparative_analysis'", "mio.ExportPanel(",
                 "comparative_io.export(", "comparative_io.export_paths(",
                 "comparative_io.save_classifier(", "comparative_io.load_classifier(",
                 "comparative_io.gallery_defaults(", "os._exit(0)"):
        assert call in text, call
    # no home-made browse helpers, no second module copies, no reloads, no
    # silent writes in cells, no banners
    for gone in ("tkinter", "from src.", "importlib.reload", "workspace.setup_notebook(",
                 ".to_csv(", "torch.save(", "plt.savefig(", "pickle.dump(", "'=' * 60",
                 '"=" * 60', "from tqdm", "'latent_dim': 32"):
        assert gone not in text, gone
    assert "mio.line(" in text
    # save_and_show through the module (the run record wraps it there)
    assert re.search(r"(?<![\w.])save_and_show\(", text) is None
    assert "visualization_utils.save_and_show(" in text


def test_the_notebook_look():
    markdown = _cells("markdown")
    assert "#c9a27e" in markdown[0] and "COMPARATIVE ANALYSIS" in markdown[0]
    assert markdown[1].startswith("**Reads**") and "**Writes**" in markdown[1]
    assert "**Environment**" in markdown[1] and "**Workflow:**" in markdown[1]
    headings = [l for cell in markdown for l in cell.splitlines() if l.startswith("#")]
    assert all("<h1" not in h and "<h2" not in h for h in headings)
    parts = [h for h in headings if h.startswith("## ")]
    titles = ["1. LOAD DATA", "2. CLASSIFIER TRAINING", "3. CONDITION COMPARISON",
              "4. ANALYSIS", "5. EXPORT", "FINISH"]
    assert len(parts) == len(titles)
    assert all(t in h for t, h in zip(titles, parts))
    assert all(h.startswith("### ") for h in headings if "border-radius:4px" in h)
    assert all("border-radius" in h for h in headings if h.startswith("### "))
    assert b"\r\n" in NOTEBOOK.read_bytes()
