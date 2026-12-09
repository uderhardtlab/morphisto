"""
tests/test_run_record_summary.py
The run record writes itself (report.html after every event) and opens with
a readable list of the steps (src/morphisto_summary.py); button clicks and
cell errors are steps.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ipywidgets as widgets  # noqa: E402

import morphisto_audit  # noqa: E402
import morphisto_summary as ms  # noqa: E402
import morphisto_widgets as mw  # noqa: E402


def ev(ts, event, **data):
    return {"ts": f"2026-12-08T{ts}", "notebook": "D_image_restoration", "event": event, **data}


START = dict(user="uderhardt", machine="numitor", python="3.9")
INPUT = {"image": "D:/data/NA13.2_crop.ims"}


def test_runs_fold_idle_openings_and_tell_the_steps():
    events = [
        ev("16:32:40", "notebook_start", **START), ev("16:32:40", "hooks_installed", count=8),
        ev("16:32:40", "inputs", files=INPUT),
        ev("16:32:53", "notebook_start", **START), ev("16:32:53", "inputs", files=INPUT),
        ev("16:33:01", "notebook_start", **START), ev("16:33:01", "inputs", files=INPUT),
        ev("16:40:06", "notebook_start", **START), ev("16:40:06", "inputs", files=INPUT),
        ev("16:41:00", "action", label="Preview", seconds=2.0, inner=0),
        ev("16:41:20", "action", label="Preview", seconds=2.4, inner=0),
        ev("16:41:47", "derived_channel", name="b3Tub clean", formula="b3Tub A594 - Iba1 A555"),
        ev("16:41:48", "action", label="Commit", seconds=0.2, inner=1),      # told by its step
        ev("16:42:00", "plot_saved", args={"name": "mip"}, result={}),
        ev("16:42:01", "plot_saved", args={"name": "hist"}, result={}),
        ev("16:57:07", "export", files=[
            {"label": "image", "path": "D:\\data\\D\\NA13.2_crop_restored.ims", "bytes": 306348283},
            {"label": "report", "path": "D:\\data\\D\\NA13.2_crop_restored.html", "bytes": 2048}],
           seconds=95.0),
        ev("16:58:00", "action", label="Write", seconds=1.0, inner=0,
           error="PermissionError: locked"),
    ]
    rs = ms.runs(events)
    assert len(rs) == 2 and rs[0].idle and rs[0].times == 3
    steps = [s.text for s in rs[1].steps]
    assert steps == [
        "Preview (4 s)",                                      # x2, folded
        "New channel b3Tub clean = b3Tub A594 - Iba1 A555",
        "Saved 2 plots: mip, hist",
        "Wrote 2 files: NA13.2_crop_restored.ims (306 MB), NA13.2_crop_restored.html (2.0 kB)"
        " in 2 min",
        "Write failed: PermissionError: locked",
    ]
    assert rs[1].steps[0].count == 2 and rs[1].errors == 1
    g = ms.glance(events)
    assert g["runs"] == 4 and g["files"] == 2 and g["errors"] == 1
    assert g["inputs"] == INPUT

    page = ms.summary_html(events, "D_image_restoration")
    assert "At a glance" in page and "Run 1&ndash;3" in page and "opened 3 times" in page
    assert "Run 4 &middot;" in page                         # counted after the folded three
    assert 'title="D:/data/NA13.2_crop.ims"' in page          # full path on hover
    lines = ms.summary_lines(events)
    assert lines[0].startswith("Run 8 Dec 2026, 16:40 -- NA13.2_crop.ims")
    assert lines[1].endswith("Preview (4 s)  (x2)") and "Write failed" in lines[-1]


def test_any_event_reads_as_a_sentence():
    s = ms.describe(ev("10:00:00", "training run", folder="D:/runs/2026-12-08_1012",
                       epochs=40, shape=[96, 512, 512], settings={"lr": 1e-4}))
    assert s.text == "Training run: folder: 2026-12-08_1012, epochs: 40, shape: 96 x 512 x 512"
    s = ms.describe(ev("10:00:00", "load", file="D:/x/stack.ims", channel="DAPI", level=1,
                       shape=[96, 1792, 1792], voxel_um=[1.2, 0.922, 0.922]))
    assert s.text == ("Loaded DAPI (level 1) of stack.ims: 96 x 1792 x 1792, "
                      "voxel 1.2 x 0.922 x 0.922 um")
    s = ms.describe(ev("10:00:00", "cell_error", cell="Export into the results folder",
                       error_type="NameError", error_msg="name 'x' is not defined"))
    assert s.kind == "error" and "cell \u201cExport into" in s.text
    assert ms.describe(ev("10:00:00", "hooks_installed", count=3)) is None
    assert ms.title("E+_repair_labels") == "E+ \u00b7 Repair labels"


@pytest.fixture
def audit(tmp_path, monkeypatch):
    monkeypatch.setattr(morphisto_audit, "_CURRENT_AUDIT", None)
    monkeypatch.setattr(morphisto_audit, "AUTOSAVE_DELAY_S", 0.05)
    a = morphisto_audit.Audit.create("C_deconvolution", tmp_path / "C_deconvolution")
    yield a
    if a._timer is not None:
        a._timer.cancel()


def test_the_report_writes_itself(audit):
    report = audit.report_path
    audit.log_event("inputs", files={"image": "D:/x/stack.ims"})      # at once
    assert report.exists() and "stack.ims" in report.read_text(encoding="utf-8")
    audit.log_event("load", file="D:/x/stack.ims", channel="DAPI", shape=[4, 8, 8])
    deadline = time.time() + 5
    while "Loaded DAPI" not in report.read_text(encoding="utf-8") and time.time() < deadline:
        time.sleep(0.05)
    page = report.read_text(encoding="utf-8")
    assert "Loaded DAPI" in page
    assert page.index("At a glance") < page.index("Steps") < page.index("Inputs chosen")
    assert page.index("Inputs chosen") < page.index("Event counts") < page.index("Full Event Log")
    assert "C \u00b7 Deconvolution" in page and "kept up to date automatically" in page


def test_clicks_are_steps(audit):
    out = widgets.Output()
    btn = widgets.Button(description="Compute PSF")
    calls = []

    @mw.handler(out, btn, busy="computing...")
    def compute(_=None):
        calls.append(1)

    compute()
    act = audit.events[-1]
    assert act["event"] == "action" and act["label"] == "Compute PSF" and act["inner"] == 0

    @mw.handler(out, btn)
    def export(_=None):
        audit.log_event("export", files=[{"label": "image", "path": "D:/x/a.ims", "bytes": 10}])

    export()
    assert audit.events[-1]["inner"] == 1

    @mw.handler(out)
    def _on_run_deconvolution(_=None):
        raise ValueError("no PSF yet")

    _on_run_deconvolution()
    act = audit.events[-1]
    assert act["label"] == "Run deconvolution" and act["error"] == "ValueError: no PSF yet"
    page = audit.report_path.read_text(encoding="utf-8")            # an error writes at once
    assert "Run deconvolution failed: ValueError: no PSF yet" in page
    texts = [s.text for s in ms.runs(audit.events)[-1].steps]
    assert texts == ["Compute PSF", "Wrote 1 file: a.ims (10 B)",
                     "Run deconvolution failed: ValueError: no PSF yet"]


def test_a_cell_error_is_recorded(audit):
    class Info:
        raw_cell = "# Export into the results folder\nx = undefined_name\n"

    class Result:
        error_before_exec = None
        error_in_exec = NameError("name 'undefined_name' is not defined")
        info = Info()

    handlers = []

    class Events:
        def register(self, name, fn):
            handlers.append((name, fn))

    class Shell:
        events = Events()

    import IPython
    morphisto_audit._CELL_HOOK_INSTALLED = False
    orig = IPython.get_ipython
    IPython.get_ipython = lambda: Shell()
    try:
        morphisto_audit._install_cell_hook()
    finally:
        IPython.get_ipython = orig
        morphisto_audit._CELL_HOOK_INSTALLED = False
    assert handlers[0][0] == "post_run_cell"
    handlers[0][1](Result())
    e = audit.events[-1]
    assert e["event"] == "cell_error" and e["cell"] == "Export into the results folder"
    assert e["error_type"] == "NameError"
