"""
tests/test_morphisto_io.py
The shared notebook toolkit (src/morphisto_io.py): remembered inputs, the
results folder with its run record, the export panel that never replaces a
file without asking, the notebook lock and the pipeline bar.
"""

from __future__ import annotations

import builtins
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ipywidgets as widgets  # noqa: E402

import morphisto_io as mio  # noqa: E402
import morphisto_widgets as mw  # noqa: E402
import workspace  # noqa: E402


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Workspace config, saved inputs and notebook globals in *tmp_path*."""
    monkeypatch.setattr(workspace, "_CONFIG_PATH", tmp_path / "workspace.json")
    monkeypatch.setattr(mw, "_DEFAULTS_DIR", tmp_path)
    for name in ("MORPHISTO_NOTEBOOK_NAME", "OUTPUT_DIR", "MORPHISTO_OUTPUT_DIR",
                 "MORPHISTO_AUDIT_DIR"):
        monkeypatch.delattr(builtins, name, raising=False)
    import morphisto_audit
    monkeypatch.setattr(morphisto_audit, "_CURRENT_AUDIT", None)
    data = tmp_path / "data"
    data.mkdir()
    (data / "stack.ims").write_bytes(b"x")
    return data


def test_names_with_additions(tmp_path):
    assert mio.with_addition(tmp_path / "a.tif", " v2 / CD44 ") == tmp_path / "a_v2-CD44.tif"
    assert mio.with_addition(tmp_path / "a.ome.tiff", "x").name == "a_x.ome.tiff"
    assert mio.with_addition(tmp_path / "a.recipe.json", "x").name == "a_x.recipe.json"
    assert mio.with_addition(tmp_path / "a.tif", " _-") == tmp_path / "a.tif"
    assert mio.with_addition(tmp_path / "noext", "x").name == "noext_x"
    assert mio.join_additions("v2", "", " new ") == "v2_new"
    out = tmp_path / "a.csv"
    assert mio.free_addition([out], "v2") == "v2"
    mio.with_addition(out, "v2").touch()
    assert mio.free_addition([out], "v2") == "v2-2"
    assert mio.size_text(812) == "812 B" and mio.size_text(4.2e6) == "4.2 MB"
    assert mio.size_text(131e9) == "131 GB"


def test_remembered_inputs_fill_blanks_only(isolated):
    data = isolated
    a = widgets.Text()
    b = widgets.Text(value="pre-filled by an earlier step")
    c = widgets.Dropdown(options=["x", "y"], value="x")
    mem = mio.Remembered("Z_test", {"image": a, "labels": b, "mode": c})
    assert mem.fill() == 0                                    # nothing saved yet
    a.value, b.value, c.value = str(data / "stack.ims"), str(data / "gone.tif"), "y"
    mem.save()
    a2, b2, c2 = widgets.Text(), widgets.Text(value="newest"), widgets.Dropdown(
        options=["x", "y"], value="x")
    mio.Remembered("Z_test", {"image": a2, "labels": b2, "mode": c2}).fill()
    assert a2.value == str(data / "stack.ims")               # remembered
    assert b2.value == "newest"                               # pre-filled value kept
    assert c2.value == "y"
    a3 = widgets.Text()
    b3 = widgets.Text()
    mio.Remembered("Z_test", {"image": a3, "labels": b3}).fill()
    assert b3.value == ""                                     # file gone: not filled


def test_results_folder_run_record_and_export(isolated, monkeypatch, capsys):
    data = isolated
    out = mio.open_results("I_cytometry_analysis", data / "stack.ims",
                           {"image": data / "stack.ims", "session": ""})
    assert out == data / "I_cytometry_analysis" and out.is_dir()
    text = capsys.readouterr().out
    assert "Results    : " in text and "Workspace  : " in text
    audit = mio.current_audit()
    assert audit is not None and audit.dir == out
    assert audit.events[-1]["event"] == "inputs"
    assert audit.events[-1]["files"] == {"image": str(data / "stack.ims")}

    written = []

    def plan(add):
        return {"table": mio.with_addition(out / "stack_table.csv", add),
                "gates": mio.with_addition(out / "stack_gates.json", add)}

    def write(paths):
        for p in paths.values():
            p.write_text("data")
        written.append(dict(paths))
        side = paths["table"].with_suffix(".json")
        side.write_text("{}")
        return {"record": side}

    panel = mio.ExportPanel(plan, write, settings=lambda: {"threshold": 3})
    panel.refresh()
    assert "stack_table.csv" in panel.files.value and "new" in panel.files.value
    panel.export()                                            # nothing exists: written
    assert len(written) == 1 and (out / "stack_table.csv").exists()
    assert set(panel.written) == {"table", "gates", "record"}
    ev = audit.events[-1]
    assert ev["event"] == "export" and ev["settings"] == {"threshold": 3}
    assert {Path(r["path"]).name for r in ev["files"]} == {
        "stack_table.csv", "stack_gates.json", "stack_table.json"}
    assert "exists" in panel.files.value
    panel.export()                                            # exists now: asks first
    assert len(written) == 1 and panel.ask.box.layout.display != "none"
    assert panel.ask.w_add.value == "new"
    panel.ask.write_new()                                     # with the addition
    assert len(written) == 2 and (out / "stack_table_new.csv").exists()
    panel.export()
    assert panel.ask.w_add.value == "new-2"                  # the next free one
    panel.ask.overwrite()
    assert written[-1]["table"] == out / "stack_table.csv"
    panel.w_add.value = "v2"                                  # the user's own addition
    panel.export()
    assert written[-1]["table"] == out / "stack_table_v2.csv"
    panel.export()
    panel.ask.write_new()                                     # both additions
    assert written[-1]["table"] == out / "stack_table_v2_new.csv"
    panel.export()
    panel.ask.cancel()                                        # cancelled: nothing written
    assert len(written) == 5

    capsys.readouterr()
    report = mio.run_record()
    assert report == out / "report.html" and report.exists()
    text = capsys.readouterr().out
    assert "Run record :" in text and "stack.ims" in text and "Written" in text
    html = report.read_text(encoding="utf-8")
    assert "Inputs chosen" in html and "Files written" in html and "stack_gates" in html


def test_the_question_shows_the_names_the_export_writes(tmp_path):
    # a notebook whose names take the addition before their ending (G, F, E):
    # the question previews, suggests and checks those names, not with_addition's
    def plan(add):
        mid = f"_{add}" if add else ""
        return {"cells": tmp_path / f"S1{mid}_mac-labels.tif"}

    written = []
    panel = mio.ExportPanel(plan, lambda paths: [p.write_bytes(b"x") for p in paths.values()]
                            and written.append(dict(paths)))
    panel.export()
    (tmp_path / "S1_new_mac-labels.tif").write_bytes(b"x")       # 'new' is taken too
    panel.export()
    assert panel.ask.w_add.value == "new-2"
    assert "S1_new-2_mac-labels.tif" in panel.ask.result.value
    panel.ask.w_add.value = "new"
    assert "exists too" in panel.ask.result.value and panel.ask.btn_new.disabled
    panel.ask.w_add.value = "v3"
    panel.ask.write_new()
    assert written[-1]["cells"] == tmp_path / "S1_v3_mac-labels.tif"


def test_export_panel_says_why_there_is_nothing_to_export(isolated):
    def plan(add):
        raise RuntimeError("run the segmentation first")

    panel = mio.ExportPanel(plan, lambda paths: None)
    panel.refresh()
    assert "run the segmentation first" in panel.files.value
    box = widgets.Checkbox(value=True)
    panel = mio.ExportPanel(lambda add: {"a": "x.csv"} if box.value else {},
                            lambda paths: None, options=[box])
    panel.refresh()
    box.value = False                                         # the list follows the options
    assert "nothing selected" in panel.files.value


def test_run_record_before_any_input(isolated, capsys):
    assert mio.run_record() is None
    assert "none yet" in capsys.readouterr().out


def test_guarded_write(tmp_path):
    out = mw.output_area()
    ask = mio.AskName(out)
    calls = []
    target = tmp_path / "x.tif"
    assert mio.guarded_write([target], calls.append, ask)
    assert calls == [""]
    target.touch()
    assert not mio.guarded_write([target], calls.append, ask, suggestion="v")
    assert calls == [""] and ask.w_add.value == "v"
    ask.write_new()
    assert calls == ["", "v"]


def test_notebook_lock(tmp_path, monkeypatch):
    nb = tmp_path / "Z_test.ipynb"
    nb.write_text(json.dumps({"cells": []}))
    monkeypatch.setenv("JPY_SESSION_NAME", str(nb))
    btn = mio.lock_button()
    assert btn is not None and not btn.value and btn.description == "Unlocked"
    btn.value = True
    assert not os.access(nb, os.W_OK) and btn.description.startswith("Locked")
    with pytest.raises(PermissionError):
        nb.write_text("{}")
    btn.value = False
    assert os.access(nb, os.W_OK)
    monkeypatch.delenv("JPY_SESSION_NAME")
    monkeypatch.chdir(tmp_path)
    assert mio.notebook_file("Z_test") == nb.resolve()        # found by name
    assert mio.lock_button("no_such_notebook") is None


def test_a_second_load_logs_once_to_the_new_record(isolated):
    # loading twice in one kernel makes a new record; hooked functions then log
    # to it alone (not to both)
    import types

    from morphisto_audit import Audit

    mod = types.ModuleType("fake_plots")
    mod.save = lambda name: name
    first = Audit.create("G_x", isolated / "one")
    first._wrap_function(mod, "save", "plot_saved")
    second = Audit.create("G_x", isolated / "two")
    second._wrap_function(mod, "save", "plot_saved")
    mod.save("a")
    assert [e["event"] for e in second.events].count("plot_saved") == 1
    assert [e["event"] for e in first.events].count("plot_saved") == 0


def test_pipeline_bar_in_step_colours():
    html = mw.status_bar_html("I", mw.PIPELINE_STEPS)
    assert mw.STEP_COLORS["I"] in html and "color: #000" in html   # light: black text
    assert mw._text_on("#1e3a8a") == "#fff" and mw._text_on("#eaa75e") == "#000"
    assert set(mw.STEP_COLORS) == set(mw.PIPELINE_STEPS)
