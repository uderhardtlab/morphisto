"""
src/morphisto_summary.py
The readable part of a notebook's run record: what was done, step by step.

The run record (:mod:`morphisto_audit`) keeps every event as one JSON line.
This module turns those events into plain sentences -- "Input: stack.ims",
"Loaded DAPI (level 0) of stack.ims: 96 x 3584 x 3584", "Wrote 2 files:
stack_deconv.ims (1.2 GB), stack_deconv.json" -- grouped into *runs* (a run
starts each time LOAD DATA opens the record) and shown at the top of
``report.html`` and by ``morphisto_io.run_record()``.

Pure functions of the event list: :func:`runs` (the runs and their steps),
:func:`glance` (the key facts), :func:`summary_html`, :func:`summary_lines`.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

# events that are not steps: a run's start is its header, the rest is plumbing
_SKIP = {"notebook_start", "hooks_installed", "sidecar_written"}
_ERRORS = {"error", "cell_error"}
MAX_RUNS = 20                                     # older runs: see the event log


# ----------------------------------------------------------------------------
# Small formatting helpers
# ----------------------------------------------------------------------------

def _is_path(value) -> bool:
    s = str(value)
    return isinstance(value, str) and ("/" in s or "\\" in s) and bool(Path(s).suffix or Path(s).name)


def file_name(value) -> str:
    """The file name of a path (the text itself when it is none)."""
    s = str(value)
    return Path(s).name or s


def size_text(n_bytes) -> str:
    if not isinstance(n_bytes, (int, float)):
        return ""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n_bytes >= scale:
            v = n_bytes / scale
            return f"{v:.0f} {unit}" if v >= 100 else f"{v:.1f} {unit}"
    return f"{int(n_bytes)} B"


def seconds_text(s) -> str:
    if not isinstance(s, (int, float)):
        return ""
    if s < 1:
        return ""
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


def _human(key: str) -> str:
    return str(key).replace("_", " ").strip()


def _shape(v) -> str:
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) for x in v):
        return " x ".join(f"{x:g}" if isinstance(x, float) else str(x) for x in v)
    return str(v)


def _value(key: str, v) -> Optional[str]:
    """*v* in a few words, or None to leave it out."""
    if v is None or v == "" or v == [] or v == {}:
        return None
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (int,)):
        return str(v)
    if isinstance(v, str):
        if _is_path(v):
            return file_name(v)
        return v if len(v) <= 60 else v[:57] + "..."
    if isinstance(v, (list, tuple)):
        if "shape" in key or (len(v) <= 4 and all(isinstance(x, (int, float)) for x in v)):
            return _shape(v)
        if len(v) <= 4 and all(isinstance(x, str) for x in v):
            return ", ".join(file_name(x) if _is_path(x) else x for x in v)
        return f"{len(v)} items"
    if isinstance(v, dict):
        return None                                # nested settings: the event log has them
    return str(v)[:60]


def digest(data: Dict, limit: int = 6, skip: Sequence[str] = ()) -> str:
    """``key: value, ...`` of the first *limit* readable entries of *data*."""
    parts = []
    for k, v in data.items():
        if k in skip or k in ("ts", "notebook", "event"):
            continue
        text = _value(k, v)
        if text is not None:
            parts.append(f"{_human(k)}: {text}")
    more = len(parts) - limit
    return ", ".join(parts[:limit]) + (f", ... (+{more})" if more > 0 else "")


# ----------------------------------------------------------------------------
# One event -> one step
# ----------------------------------------------------------------------------

@dataclass
class Step:
    """One line of the summary.  *parts* alternate text and ``(file name,
    full path)`` pairs, so the HTML can show names with the path on hover."""

    ts: str
    parts: list
    kind: str = "step"                 # step | input | export | error
    key: str = ""                      # steps with the same key fold together
    count: int = 1
    end_ts: str = ""
    names: list = field(default_factory=list)   # folded plots: their names
    seconds: float = 0.0                         # a click: how long it took (summed when folded)

    @property
    def text(self) -> str:
        return "".join(p if isinstance(p, str) else p[0] for p in self.parts)


def _file(path) -> tuple:
    return (file_name(path), str(path))


def _files(items: Sequence, sizes: Sequence = ()) -> list:
    parts: list = []
    for i, p in enumerate(items):
        if i:
            parts.append(", ")
        parts.append(_file(p))
        size = size_text(sizes[i]) if i < len(sizes) else ""
        if size:
            parts.append(f" ({size})")
    return parts


def _inputs(e: Dict) -> Step:
    files = e.get("files") or {}
    parts: list = ["Input: " if len(files) <= 1 else "Inputs: "]
    for i, (k, v) in enumerate(files.items()):
        if i:
            parts.append(", ")
        if len(files) > 1 or k not in ("input", "image"):
            parts.append(f"{_human(k)} ")
        parts.append(_file(v))
    return Step(e["ts"], parts, kind="input", key="inputs:" + repr(sorted(files.items())))


def _export(e: Dict) -> Step:
    rows = [r for r in (e.get("files") or []) if isinstance(r, dict)]
    n = len(rows)
    parts: list = [f"Wrote {n} file{'s' if n != 1 else ''}: "]
    parts += _files([r.get("path", "") for r in rows], [r.get("bytes") for r in rows])
    took = seconds_text(e.get("seconds"))
    if took:
        parts.append(f" in {took}")
    return Step(e["ts"], parts, kind="export", key=f"export:{e['ts']}")


def _load(e: Dict) -> Step:
    parts: list = ["Loaded "]
    if e.get("channel") not in (None, ""):
        parts.append(f"{e['channel']} ")
    if e.get("level") not in (None, 0, "0"):
        parts.append(f"(level {e['level']}) ")
    if e.get("file"):
        parts += ["of ", _file(e["file"])]
    if e.get("shape"):
        parts.append(f": {_shape(e['shape'])}")
    if e.get("voxel_um"):
        parts.append(f", voxel {_shape([round(v, 3) for v in e['voxel_um']])} um")
    return Step(e["ts"], parts, key=f"load:{e['ts']}")


def _action(e: Dict) -> Optional[Step]:
    label = str(e.get("label") or "").strip() or "Action"
    if e.get("error"):
        return Step(e["ts"], [f"{label} failed: {e['error']}"], kind="error",
                    key=f"error:{e['ts']}")
    if e.get("inner"):            # what it did is told by the steps it recorded
        return None
    secs = e.get("seconds") if isinstance(e.get("seconds"), (int, float)) else 0.0
    return Step(e["ts"], [label], key=f"action:{label}", seconds=float(secs))


def _error(e: Dict) -> Step:
    where = (f"cell “{e['cell']}”" if e.get("cell")
             else str(e.get("function") or "").strip() or "the notebook")
    what = f"{e.get('error_type', 'Error')}: {e.get('error_msg', '')}".rstrip(": ")
    return Step(e["ts"], [f"Error in {where}: {what}"], kind="error", key=f"error:{e['ts']}")


def _plot(e: Dict) -> Step:
    name = (e.get("args") or {}).get("name") or file_name((e.get("result") or {}).get("path", ""))
    return Step(e["ts"], ["Saved plot"], key="plot_saved", names=[str(name)] if name else [])


def _deconvolution(e: Dict) -> Step:
    s = e.get("settings") or {}
    bits = [f"PSF {s['psf_source'].lower()}" if s.get("psf_source") else "",
            f"NA {s['na']:g}" if isinstance(s.get("na"), (int, float)) else "",
            f"emission {s['emission_nm']} nm" if s.get("emission_nm") else "",
            f"SNR {s['snr']:g}" if isinstance(s.get("snr"), (int, float)) else "",
            f"quality {s['quality']}" if s.get("quality") else "",
            f"up to {e['n_iterations_max']} iterations" if e.get("n_iterations_max") else ""]
    on = f" on {s['channel']}" if s.get("channel") else ""
    return Step(e["ts"], [f"Deconvolution{on} ({_shape(e.get('shape', []))}): "
                          + ", ".join(b for b in bits if b)], key=f"deconv:{e['ts']}")


def _deconvolution_done(e: Dict) -> Step:
    conv = "converged" if e.get("converged") else "not converged"
    took = seconds_text(e.get("seconds"))
    return Step(e["ts"], [f"Deconvolution done: {e.get('n_iterations', '?')} iterations, {conv}"
                          + (f", {took}" if took else "")], key=f"deconv_done:{e['ts']}")


def _generic(e: Dict) -> Step:
    name = _human(e.get("event", "event"))
    rest = digest(e, skip=("duration_s",))
    for k in ("args", "result"):                  # function hooks keep their data there
        if isinstance(e.get(k), dict) and e[k]:
            sub = digest(e[k], limit=4)
            rest = ", ".join(x for x in (rest, sub) if x)
    took = seconds_text(e.get("duration_s") or e.get("seconds"))
    text = name[:1].upper() + name[1:] + (f": {rest}" if rest else "") + (f" ({took})" if took else "")
    return Step(e["ts"], [text], key=f"{e.get('event')}:{text}")


_DESCRIBE: Dict[str, Callable[[Dict], Optional[Step]]] = {
    "inputs": _inputs,
    "export": _export,
    "load": _load,
    "action": _action,
    "error": _error,
    "cell_error": _error,
    "plot_saved": _plot,
    "deconvolution": _deconvolution,
    "deconvolution_done": _deconvolution_done,
    "gif_saved": lambda e: Step(e["ts"], ["Saved GIF ", _file(e.get("path", ""))],
                                key=f"gif:{e['ts']}"),
    "derived_channel": lambda e: Step(
        e["ts"], [f"New channel {e.get('name', '?')} = {e.get('formula', '?')}"],
        key=f"derived:{e['ts']}"),
    "derived_channel_removed": lambda e: Step(
        e["ts"], [f"Removed channel {e.get('name', '?')}"], key=f"derived_rm:{e['ts']}"),
    "widget_action": lambda e: Step(
        e["ts"], [str(e.get("action", "Action")) + (
            f": {digest(e.get('params') or {})}" if e.get("params") else "")],
        key=f"widget:{e.get('action')}"),
    "snapshot": lambda e: Step(
        e["ts"], [str(e.get("label", "Snapshot")) + (
            f": {digest(e.get('values') or {})}" if e.get("values") else "")],
        key=f"snapshot:{e['ts']}"),
}


def describe(event: Dict) -> Optional[Step]:
    """The summary line of *event*, or None when it is not a step."""
    kind = event.get("event", "")
    if kind in _SKIP or "ts" not in event:
        return None
    fn = _DESCRIBE.get(kind)
    if fn is None and kind.startswith("unmixing_"):
        args = event.get("args") or {}
        took = seconds_text(event.get("duration_s"))
        return Step(event["ts"], [f"Unmixing ({args.get('method', kind[9:])})"
                                  + (f", {took}" if took else "")], key=f"unmix:{event['ts']}")
    try:
        return (fn or _generic)(event)
    except Exception:                               # an odd event never breaks the record
        return _generic(event)


def fold(steps: List[Step]) -> List[Step]:
    """Consecutive steps with the same key as one: ``Preview x5``,
    ``Saved 4 plots``."""
    out: List[Step] = []
    for s in steps:
        last = out[-1] if out else None
        if last is not None and s.key and s.key == last.key:
            last.count += 1
            last.end_ts = s.ts
            last.names += s.names
            last.seconds += s.seconds
            continue
        out.append(Step(s.ts, list(s.parts), s.kind, s.key, s.count, s.end_ts, list(s.names),
                        s.seconds))
    for s in out:
        took = seconds_text(s.seconds)
        if took:
            s.parts.append(f" ({took})")
        if s.key == "plot_saved":
            shown = ", ".join(s.names[:4]) + (", ..." if len(s.names) > 4 else "")
            s.parts = [f"Saved {s.count} plot{'s' if s.count != 1 else ''}"
                       + (f": {shown}" if shown else "")]
            s.count = 1
    return out


# ----------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------

@dataclass
class Run:
    """The events from one opening of the record (LOAD DATA) to the next."""

    start: str
    user: str = ""
    machine: str = ""
    inputs: Optional[Step] = None
    steps: List[Step] = field(default_factory=list)
    times: int = 1                       # idle runs folded into one
    end: str = ""

    @property
    def idle(self) -> bool:
        return not self.steps

    @property
    def errors(self) -> int:
        return sum(s.count for s in self.steps if s.kind == "error")


def runs(events: Sequence[Dict]) -> List[Run]:
    """The runs of *events*, oldest first; idle runs in a row with the same
    input are folded into one (``times``)."""
    out: List[Run] = []
    current: Optional[Run] = None
    pending: List[Step] = []
    for e in events:
        if e.get("event") == "notebook_start":
            if current is not None:
                current.steps = fold(pending)
            current = Run(e.get("ts", ""), str(e.get("user", "")), str(e.get("machine", "")))
            out.append(current)
            pending = []
            continue
        step = describe(e)
        if step is None:
            continue
        if current is None:                         # events before the first start
            current = Run(e.get("ts", ""))
            out.append(current)
        if step.kind == "input" and current.inputs is None and not pending:
            current.inputs = step
            continue
        pending.append(step)
    if current is not None:
        current.steps = fold(pending)

    merged: List[Run] = []
    for r in out:
        last = merged[-1] if merged else None
        if (last is not None and last.idle and r.idle and last.inputs is not None
                and r.inputs is not None and last.inputs.key == r.inputs.key):
            last.times += 1
            last.end = r.start
            continue
        merged.append(r)
    return merged


def glance(events: Sequence[Dict]) -> Dict[str, object]:
    """The key facts: first and last time, runs, the latest inputs, files
    written (and the latest export's), errors."""
    rs = runs(events)
    inputs = [e for e in events if e.get("event") == "inputs"]
    exports = [e for e in events if e.get("event") == "export"]
    n_files = sum(len(e.get("files") or []) for e in exports)
    errors = sum(1 for e in events if e.get("event") in _ERRORS
                 or (e.get("event") == "action" and e.get("error")))
    stamps = [e["ts"] for e in events if e.get("ts")]
    return {
        "first": stamps[0] if stamps else "",
        "last": stamps[-1] if stamps else "",
        "runs": sum(r.times for r in rs),
        "inputs": dict(inputs[-1].get("files") or {}) if inputs else {},
        "files": n_files,
        "exports": len(exports),
        "latest_export": [r for r in (exports[-1].get("files") or []) if isinstance(r, dict)]
        if exports else [],
        "errors": errors,
    }


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------

def _when(ts: str) -> str:
    """``2026-12-08T16:40:06`` -> ``8 Dec 2026, 16:40``."""
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})", ts or "")
    if not m:
        return ts or ""
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    y, mo, d, hh, mm = m.groups()
    return f"{int(d)} {months[int(mo) - 1]} {y}, {hh}:{mm}"


def _clock(ts: str) -> str:
    return ts[11:19] if len(ts or "") >= 19 else (ts or "")


def _parts_html(parts: list) -> str:
    out = []
    for p in parts:
        if isinstance(p, str):
            out.append(html.escape(p))
        else:
            out.append(f'<code title="{html.escape(p[1])}">{html.escape(p[0])}</code>')
    return "".join(out)


def _step_html(s: Step) -> str:
    times = f' <span class="times">&times;{s.count}</span>' if s.count > 1 else ""
    span = _clock(s.ts) + (f"&ndash;{_clock(s.end_ts)}"
                           if s.end_ts and _clock(s.end_ts) != _clock(s.ts) else "")
    return (f'<li class="{s.kind}"><span class="clock">{span}</span>'
            f'<span class="what">{_parts_html(s.parts)}{times}</span></li>')


def title(notebook: str) -> str:
    """``C_deconvolution`` -> ``C · Deconvolution``."""
    m = re.match(r"^([A-Z]\+?)_(.+)$", notebook or "")
    if not m:
        return (notebook or "").replace("_", " ")
    words = m.group(2).replace("_", " ")
    return f"{m.group(1)} · {words[:1].upper()}{words[1:]}"


def summary_html(events: Sequence[Dict], notebook: str = "") -> str:
    """The top of ``report.html``: *At a glance* and the *Steps* of each run."""
    g = glance(events)
    rs = runs(events)
    rows = []
    if g["first"]:
        span = _when(g["first"]) + (f" &rarr; {_when(g['last'])}" if g["last"] != g["first"] else "")
        rows.append(("When", f"{span} &middot; {g['runs']} run{'s' if g['runs'] != 1 else ''}"))
    if g["inputs"]:
        rows.append(("Input", ", ".join(
            f'<code title="{html.escape(str(v))}">{html.escape(file_name(v))}</code>'
            + (f" <span class='muted'>({html.escape(_human(k))})</span>"
               if k not in ("input", "image") else "")
            for k, v in g["inputs"].items())))
    if g["files"]:
        latest = ", ".join(
            f'<code title="{html.escape(str(r.get("path", "")))}">'
            f'{html.escape(file_name(r.get("path", "")))}</code>'
            + (f" <span class='muted'>{size_text(r.get('bytes'))}</span>"
               if size_text(r.get("bytes")) else "")
            for r in g["latest_export"])
        rows.append(("Written", f"{g['files']} file{'s' if g['files'] != 1 else ''} in "
                                f"{g['exports']} export{'s' if g['exports'] != 1 else ''}"
                                + (f"; the latest: {latest}" if latest else "")))
    else:
        rows.append(("Written", "<span class='muted'>nothing exported yet</span>"))
    rows.append(("Errors", f"<span class='bad'>{g['errors']}</span>" if g["errors"]
                 else "<span class='good'>none</span>"))

    out = ['<section class="glance"><h2>At a glance</h2><table class="kv">']
    out += [f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows]
    out.append("</table></section>")

    out.append('<section class="steps"><h2>Steps</h2>')
    if not rs:
        out.append("<p class='muted'>nothing recorded yet</p>")
    hidden = max(0, len(rs) - MAX_RUNS)
    i = sum(r.times for r in rs[:hidden]) + 1       # runs are counted with the folded ones
    if hidden:
        out.append(f"<p class='muted'>{i - 1} earlier run{'s' if i != 2 else ''} "
                   "-- see the full event log below</p>")
    for r in rs[hidden:]:
        who = f" &middot; {html.escape(r.user)}" if r.user else ""
        who += f" on {html.escape(r.machine)}" if r.machine and r.user else ""
        inp = f" &middot; {_parts_html(r.inputs.parts[1:])}" if r.inputs else ""
        if r.idle:
            times = (f"opened {r.times} times, {_clock(r.start)}&ndash;{_clock(r.end)}"
                     if r.times > 1 else "opened")
            out.append(f'<div class="run idle"><span class="runhead">Run {i}'
                       f'{"" if r.times == 1 else f"&ndash;{i + r.times - 1}"}</span> '
                       f'{_when(r.start)}{inp} &middot; <span class="muted">{times}, '
                       f'nothing else done</span></div>')
            i += r.times
            continue
        out.append(f'<div class="run"><div class="runhead">Run {i} &middot; {_when(r.start)}'
                   f'{who}{inp}</div><ol>')
        out += [_step_html(s) for s in r.steps]
        out.append("</ol></div>")
        i += r.times
    out.append("</section>")
    return "".join(out)


def summary_lines(events: Sequence[Dict], last_runs: int = 1) -> List[str]:
    """The steps of the latest *last_runs* runs as text lines, for the notebook."""
    lines = []
    for r in runs(events)[-last_runs:]:
        inp = f" -- {r.inputs.text[r.inputs.text.index(':') + 2:]}" if r.inputs else ""
        lines.append(f"Run {_when(r.start)}{inp}")
        if r.idle:
            lines.append("  nothing done yet")
        for n, s in enumerate(r.steps, 1):
            times = f"  (x{s.count})" if s.count > 1 else ""
            lines.append(f"  {n:>2}. {_clock(s.ts)}  {s.text}{times}")
    return lines


SUMMARY_CSS = """
  .glance table.kv th { width: 90px; }
  .muted { color: #888; }
  .good { color: #2e7d32; font-weight: 600; }
  .bad { color: #c62828; font-weight: 600; }
  .run { background: white; border: 1px solid #dde; border-left: 4px solid #5fc4b4;
         border-radius: 0 6px 6px 0; padding: 8px 14px; margin: 10px 0; }
  .run.idle { border-left-color: #ccd; color: #555; padding: 6px 14px; }
  .runhead { color: #335; font-weight: 600; }
  .run ol { margin: 6px 0 2px 0; padding-left: 26px; }
  .run li { margin: 3px 0; }
  .run li .clock { color: #888; font-family: Consolas, monospace; font-size: 0.85em;
                   margin-right: 10px; }
  .run li.input .what { color: #335; }
  .run li.export .what { color: #1b5e20; }
  .run li.error .what { color: #c62828; font-weight: 600; }
  .times { color: #557; font-size: 0.85em; background: #eef; border-radius: 8px;
           padding: 0 6px; margin-left: 4px; }
"""
