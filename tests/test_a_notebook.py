"""Notebook A (alignment): its cells compile, choose inputs with the shared
rows, write into the results folder only after asking, and carry the
notebook's look."""
import json
import re
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "morphisto" / "A_alignment.ipynb"


def _cells(kind):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == kind]


def test_cells_compile_and_follow_the_house_standard():
    code = _cells("code")
    for cell in code:
        compile(cell, "<cell>", "exec")
    text = "\n".join(code)
    for call in ("init('A')", "IBEXAligner(", "TileAligner(", "discover_tiles(",
                 "mw.file_row(", "mw.multi_file_row(", "mw.dir_row(",
                 'mio.Remembered("A_alignment"', 'mio.Remembered("A_alignment_tiles"',
                 'mio.Remembered("A_alignment_export"', "inputs.save()", "tile_inputs.save()",
                 'mio.open_results("A_alignment", REFERENCE_IMS',
                 'mio.open_results("A_alignment", TILE_REF_FOLDER.parent',
                 "alignment_io.ask_before_run(", "alignment_io.log_to(",
                 "alignment_io.record_run(", "log_to_file=False",
                 "alignment_io.save_defaults(", "alignment_io.apply_defaults(",
                 "mio.ExportPanel(", "alignment_io.export_channels(",
                 "os._exit(0)"):
        assert call in text, call
    # no home-made browse dialogs, path constants, output folders or json defaults
    for gone in ("_browse_file(", "_browse_directory(", "tkinter", "New folder",
                 "ibex_shared_defaults", "OUTPUT_DIR", "TILE_OUTPUT", "json.dump",
                 "'=' *", '"=" *', "tifffile.imwrite"):
        assert gone not in text, gone
    assert "mio.line(" in text
    # the tile panel's boxes have names of their own (the whole-volume switch
    # must not show or hide them)
    tiles = next(cell for cell in code if "w_tile_method = widgets.Dropdown(" in cell)
    assert not re.search(r"\b(flow|block|clahe)_box\b", tiles)


def test_the_notebook_look():
    markdown = _cells("markdown")
    assert "#6fa8dc" in markdown[0] and "ALIGNMENT" in markdown[0]
    assert markdown[1].startswith("**Reads**") and "**Writes**" in markdown[1]
    assert "**Environment** -- `danuser`" in markdown[1]
    headings = [l for cell in markdown for l in cell.splitlines() if l.startswith("#")]
    assert all("<h1" not in h and "<h2" not in h for h in headings)
    parts = [h for h in headings if h.startswith("## ")]
    assert [re.search(r">([^<]+)</span>", h).group(1) for h in parts] == [
        "1. WHOLE-VOLUME ALIGNMENT", "2. TILE ALIGNMENT", "3. EXPORT", "FINISH"]
    assert all(h.startswith("### ") for h in headings if "border-radius:4px" in h)
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat_minor"] == 4 and not any("id" in c for c in nb["cells"])
    assert b"\r\n" in NOTEBOOK.read_bytes()
