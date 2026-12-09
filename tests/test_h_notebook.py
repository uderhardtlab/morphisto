"""Notebooks H and H v2 (morphology analysis): their cells compile, follow
the house standard (inputs remembered, results folder + run record at the
load, the export panel, FINISH) and log their plots in the run record."""
import builtins
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
NOTEBOOKS = {"H_morphology_analysis": "H_morphology_analysis",
             "H_morphology_analysis_v2": "H_morphology_analysis_v2"}


def _cells(name, kind):
    nb = json.loads((ROOT / "notebooks" / "morphisto" / f"{name}.ipynb").read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == kind]


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_cells_compile_and_follow_the_standard(name):
    code = _cells(name, "code")
    for cell in code:
        compile("\n".join(l for l in cell.splitlines()
                          if not l.lstrip().startswith(("%", "!"))), "<cell>", "exec")
    text = "\n".join(code)
    init = "init('H')" if name == "H_morphology_analysis" else \
        "init('H', notebook='H_morphology_analysis_v2')"
    for call in (init, "import morphisto_io as mio", f"load_panel.remember('{name}')",
                 "inputs.fill()", "inputs.save()", f"results='{name}'",
                 f"mio.open_results('{name}', load_inputs.labels",
                 f"morphology_inputs.latest_analysis(workspace.get_working_directory(),",
                 f"folders=['{name}']", "morphology_export.MorphologyExport(",
                 "mio.ExportPanel(", "os._exit(0)",
                 "mw._DEFAULTS_DIR / 'cluster_rep_defaults.json'",
                 "mw._DEFAULTS_DIR / 'rotating_gallery_defaults.json'"):
        assert call in text, call
    for gone in ("workspace.setup_notebook(", "from morphisto_audit import Audit",
                 "render_html_report", "Path.cwd().parent / 'src' /", "print('Ready')",
                 "from visualization_utils import save_and_show", ".to_csv(output_dir",
                 "'cluster_shapes_rotating.gif'"):
        assert gone not in text, gone
    # plots through the module, bound once the run record (and its hook) exists
    load = next(cell for cell in code if "mio.open_results(" in cell)
    assert load.index("save_and_show = visualization_utils.save_and_show") > \
        load.index("mio.open_results(")
    assert "'=' * 60" not in text


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_the_notebook_look(name):
    markdown = _cells(name, "markdown")
    assert "#7a9033" in markdown[0] and "MORPHOLOGY ANALYSIS" in markdown[0]
    assert markdown[1].startswith("**Reads** -- ") and f"`<data folder>/{name}/`" in markdown[1]
    assert "**Environment** -- `danuser`" in markdown[1]
    headings = [l for cell in markdown for l in cell.splitlines() if l.startswith("#")]
    parts = [re.sub(r"<[^>]+>", "", h)[3:] for h in headings if h.startswith("## ")]
    numbered = parts[:-1]
    assert [p.split(". ", 1)[0] for p in numbered] == [str(k) for k in
                                                       range(1, len(numbered) + 1)]
    assert numbered[0] == "1. LOAD DATA" and numbered[-1].endswith("EXPORT")
    assert parts[-1] == "FINISH"
    assert all(h.startswith("### ") for h in headings if "border-radius:4px" in h)
    assert b"\r\n" in (ROOT / "notebooks" / "morphisto" / f"{name}.ipynb").read_bytes()
    load_note = next(cell for cell in markdown if cell.startswith("- **Cells**"))
    assert f"`<workspace>/{name}`" in load_note                  # says the truth (v2)


def test_plots_reach_the_run_record(tmp_path, monkeypatch):
    """The load cell's binding: save_and_show of visualization_utils taken
    after open_results logs every plot in the notebook's run record."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    import morphisto_audit
    import morphisto_io as mio
    import morphisto_widgets as mw
    import visualization_utils
    import workspace

    monkeypatch.setattr(workspace, "_CONFIG_PATH", tmp_path / "workspace.json")
    monkeypatch.setattr(mw, "_DEFAULTS_DIR", tmp_path)
    for name in ("MORPHISTO_NOTEBOOK_NAME", "OUTPUT_DIR", "MORPHISTO_OUTPUT_DIR",
                 "MORPHISTO_AUDIT_DIR"):
        monkeypatch.delattr(builtins, name, raising=False)
    monkeypatch.setattr(morphisto_audit, "_CURRENT_AUDIT", None)
    monkeypatch.setattr(visualization_utils, "save_and_show",
                        visualization_utils.save_and_show)      # undo the hook after
    labels = tmp_path / "data" / "G_cell_segmentation" / "img_mac-labels.tif"
    labels.parent.mkdir(parents=True)
    labels.write_bytes(b"x")

    mio.open_results("H_morphology_analysis", labels, {"labels": labels})
    save_and_show = visualization_utils.save_and_show  # the load cell's binding
    # the hooked function: wrapped now, or by an earlier record of this process
    # (that wrapper logs to the current record)
    assert getattr(save_and_show, "__morphisto_audited__", False)
    fig, _ = plt.subplots()
    path = save_and_show(fig, "test_plot")
    plt.close(fig)
    assert path.parent == tmp_path / "data" / "H_morphology_analysis" / "plots"
    plots = [e for e in mio.current_audit().events if e["event"] == "plot_saved"]
    assert plots and plots[-1]["args"]["name"] == "test_plot"
