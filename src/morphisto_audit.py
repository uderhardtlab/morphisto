"""MORPHISTO automatic auditing and provenance tracking.

The audit system records every meaningful action in a notebook session
without requiring per-cell instrumentation:

- Function-level hooks intercept key operations (save_and_show, exports,
  unmixing runs, file loaders) and append a structured event to a JSONL log.
- Widget hooks capture parameter snapshots when buttons are clicked.
- Sidecar files attach provenance metadata next to every exported artifact.
- An HTML report aggregates the per-notebook log into a shareable summary;
  it is rewritten automatically after every event (at once after an export
  or an error) and opens with a plain-language list of the steps
  (:mod:`morphisto_summary`).
- Button clicks routed through ``morphisto_widgets.handler`` are recorded as
  steps; an error in a cell is recorded too.

Usage in a notebook (typically called via ``morphisto_init.init``)::

    from morphisto_audit import Audit
    audit = Audit.create("B_spectral_unmixing", workspace_dir)
    audit.install_hooks()  # auto-wraps key functions

The report is kept up to date by itself; ``audit.save_report()`` writes
it at once.

Per-notebook artifacts:

    {workspace}/{notebook}/audit.jsonl     append-only event log
    {workspace}/{notebook}/report.html     rendered summary

Pipeline-wide log (aggregated):

    {workspace}/pipeline_audit.jsonl
"""

from __future__ import annotations

import base64
import builtins
import functools
import getpass
import html
import inspect
import json
import logging
import platform
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

log = logging.getLogger(__name__)

_CURRENT_AUDIT: Optional["Audit"] = None  # singleton for the active notebook

# The report is rewritten this long after the last event (a burst of events
# renders once); these events write it at once.
AUTOSAVE_DELAY_S = 1.0
_SAVE_AT_ONCE = {"inputs", "export", "error", "cell_error"}
_CELL_HOOK_INSTALLED = False


# -- Serialisation -----------------------------------------------------------

def _serialise(value: Any, depth: int = 0) -> Any:
    """Make any Python value JSON-friendly.

    Numpy arrays become a shape/dtype/min/max summary; Path objects become
    strings; large nested dicts are truncated.
    """
    if depth > 4:
        return "<...>"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        if len(value) > 32:
            return [_serialise(v, depth + 1) for v in value[:32]] + ["<truncated>"]
        return [_serialise(v, depth + 1) for v in value]
    if isinstance(value, dict):
        return {str(k): _serialise(v, depth + 1) for k, v in value.items()}
    # Numpy
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            return {
                "_type": "ndarray",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "min": float(value.min()) if value.size else None,
                "max": float(value.max()) if value.size else None,
            }
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
    except Exception:
        pass
    # Dask
    try:
        import dask.array as da
        if isinstance(value, da.Array):
            return {
                "_type": "dask.Array",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "chunks": str(value.chunks),
            }
    except Exception:
        pass
    return repr(value)[:200]


# -- Audit class -------------------------------------------------------------

class Audit:
    """Per-notebook audit recorder.

    Each call writes one JSONL line. Use ``Audit.create()`` to make a new
    instance for the active notebook (called by ``morphisto_init.init``).
    """

    def __init__(self, notebook_name: str, output_dir: Path):
        self.notebook_name = notebook_name
        self.dir = Path(output_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "audit.jsonl"
        self.report_path = self.dir / "report.html"
        # pipeline-wide log in the data folder, next to the results folders
        self.master_log_path = self.dir.parent / "pipeline_audit.jsonl"
        self._installed_hooks = False
        self._original_funcs: Dict[str, Callable] = {}
        self._session_start = datetime.now()
        self.events: list[dict] = []
        self.autosave = True
        self._timer: Optional[threading.Timer] = None
        self._render_lock = threading.Lock()
        # Replay existing events if log already exists (for re-runs)
        if self.log_path.exists():
            with open(self.log_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            self.events.append(json.loads(line))
                        except Exception:
                            pass
        # Record session-start event
        self.log_event(
            "notebook_start",
            user=getpass.getuser(),
            machine=platform.node(),
            python=sys.version.split()[0],
        )

    # ---- core logging ----

    def log_event(self, event_type: str, **data) -> None:
        """Append an event to the per-notebook log AND the master log."""
        entry = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "notebook": self.notebook_name,
            "event": event_type,
            **{k: _serialise(v) for k, v in data.items()},
        }
        self.events.append(entry)
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
            with open(self.master_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        except Exception as e:
            log.warning("Audit write failed: %s", e)
        if self.autosave:
            if event_type in _SAVE_AT_ONCE or (event_type == "action" and data.get("error")):
                self.save_report()
            else:
                self._schedule_save()

    # ---- the report, kept up to date ----

    def _schedule_save(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = threading.Timer(AUTOSAVE_DELAY_S, self.save_report)
        self._timer.daemon = True
        self._timer.start()

    def save_report(self) -> Optional[Path]:
        """Write ``report.html`` now (never raises: the notebook goes on)."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        try:
            with self._render_lock:
                return self.render_html_report(quiet=True)
        except Exception as e:
            log.warning("Run record report failed: %s", e)
            return None

    # ---- function hooks ----

    def install_hooks(self) -> None:
        """Monkey-patch key library functions to auto-log their calls.

        Idempotent: safe to call multiple times.
        """
        if self._installed_hooks:
            return

        # 1. visualization_utils.save_and_show
        try:
            import visualization_utils as vu
            self._wrap_function(
                module=vu,
                func_name="save_and_show",
                step="plot_saved",
                arg_extractor=lambda args, kwargs: {
                    "name": args[1] if len(args) > 1 else kwargs.get("name"),
                    "dpi": kwargs.get("dpi", 200),
                },
                result_extractor=lambda r: {"path": str(r)} if r else {},
            )
        except ImportError:
            pass

        # 2. spectral_export.save_ometiff
        try:
            import spectral_export as se
            self._wrap_function(
                module=se,
                func_name="save_ometiff",
                step="ometiff_saved",
                arg_extractor=lambda args, kwargs: {
                    "path": str(args[1]) if len(args) > 1 else str(kwargs.get("path", "")),
                    "channels": args[2] if len(args) > 2 else kwargs.get("channel_names"),
                    "voxel_um": args[3] if len(args) > 3 else kwargs.get("voxel_um"),
                    "shape": list(args[0].shape) if len(args) > 0 and hasattr(args[0], "shape") else None,
                },
            )
        except ImportError:
            pass

        # 3. spectral_io.load_dask
        try:
            import spectral_io as sio
            self._wrap_function(
                module=sio,
                func_name="load_dask",
                step="volume_loaded",
                arg_extractor=lambda args, kwargs: {
                    "path": str(args[0]) if args else str(kwargs.get("path", "")),
                    "level": args[1] if len(args) > 1 else kwargs.get("resolution_level", 0),
                },
                result_extractor=lambda r: {
                    "shape": list(r.shape),
                    "dtype": str(r.dtype),
                } if r is not None else {},
            )
        except ImportError:
            pass

        # 4. unmixing.run_*
        try:
            import unmixing as um
            for name in ("run_nnls", "run_nnls_weighted", "run_lstsq",
                         "run_tikhonov", "run_nmf"):
                if hasattr(um, name):
                    self._wrap_function(
                        module=um,
                        func_name=name,
                        step=f"unmixing_{name}",
                        arg_extractor=lambda args, kwargs, n=name: {
                            "method": n,
                            "matrix_shape": list(args[1].shape) if len(args) > 1 and hasattr(args[1], "shape") else None,
                            "chunk_z": kwargs.get("chunk_z"),
                            "offset": kwargs.get("offset"),
                            "alpha": kwargs.get("alpha"),
                        },
                        result_extractor=lambda r: {
                            "out_shape": list(r.shape) if hasattr(r, "shape") else (
                                list(r[0].shape) if isinstance(r, tuple) and hasattr(r[0], "shape") else None
                            ),
                        },
                    )
        except ImportError:
            pass

        _install_cell_hook()
        self._installed_hooks = True
        self.log_event("hooks_installed", count=len(self._original_funcs))

    def _wrap_function(
        self,
        module,
        func_name: str,
        step: str,
        arg_extractor: Callable[[tuple, dict], dict] = lambda a, k: {},
        result_extractor: Callable[[Any], dict] = lambda r: {},
    ) -> None:
        """Replace ``module.func_name`` with an audited wrapper."""
        original = getattr(module, func_name, None)
        if original is None:
            return
        key = f"{module.__name__}.{func_name}"
        if key in self._original_funcs:
            return  # already wrapped
        self._original_funcs[key] = original
        if getattr(original, "__morphisto_audited__", False):
            # wrapped by an earlier record of this kernel (a second load): that
            # wrapper logs to the current record -- wrapping again would log twice
            return

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            audit = Audit.current() or self      # the record of the latest load
            t0 = time.time()
            try:
                result = original(*args, **kwargs)
                audit.log_event(
                    step,
                    function=key,
                    duration_s=round(time.time() - t0, 2),
                    args=arg_extractor(args, kwargs),
                    result=result_extractor(result),
                )
                return result
            except Exception as exc:
                audit.log_event(
                    "error",
                    function=key,
                    duration_s=round(time.time() - t0, 2),
                    args=arg_extractor(args, kwargs),
                    error_type=type(exc).__name__,
                    error_msg=str(exc)[:500],
                )
                raise

        wrapper.__morphisto_audited__ = True
        setattr(module, func_name, wrapper)

    # ---- widget hooks ----

    def attach_to_button(self, button, widgets_dict: dict, label: str) -> None:
        """Snapshot widget values whenever ``button`` is clicked.

        Parameters
        ----------
        button : ipywidgets.Button
            The button to attach to.
        widgets_dict : dict
            Mapping of human-readable name -> widget instance.
        label : str
            Description of what this action does.
        """
        def _on_click(_=None):
            params = {}
            for k, w in widgets_dict.items():
                try:
                    params[k] = _serialise(w.value)
                except Exception:
                    pass
            self.log_event("widget_action", action=label, params=params)
        button.on_click(_on_click)

    def snapshot(self, label: str, **values) -> None:
        """Manually record a parameter snapshot from a cell."""
        self.log_event("snapshot", label=label, values=values)

    # ---- sidecar files ----

    def write_sidecar(self, artifact_path: Path | str, **metadata) -> Path:
        """Write a ``{artifact}.audit.json`` next to an exported file.

        The sidecar contains the full provenance for the artifact: input
        files, parameters, the pipeline step that produced it, and any
        upstream chain referenced via ``parent_artifacts``.
        """
        artifact = Path(artifact_path)
        sidecar = artifact.with_suffix(artifact.suffix + ".audit.json")
        payload = {
            "artifact": artifact.name,
            "produced_by": self.notebook_name,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "user": getpass.getuser(),
            "machine": platform.node(),
            "metadata": _serialise(metadata),
        }
        try:
            with open(sidecar, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, default=str)
            self.log_event(
                "sidecar_written", artifact=str(artifact), sidecar=str(sidecar))
        except Exception as e:
            log.warning("Sidecar write failed: %s", e)
        return sidecar

    # ---- HTML report ----

    def render_html_report(self, open_in_browser: bool = False, quiet: bool = False) -> Path:
        """Generate a self-contained HTML report from the audit log: *At a
        glance* and the *Steps* first (:mod:`morphisto_summary`), then the
        inputs, files written, plots, errors, counts and every event."""
        from morphisto_summary import SUMMARY_CSS, summary_html

        events = list(self.events)                 # events may arrive meanwhile
        # Collect plots from the plots/ folder (embedded as base64 thumbnails)
        plots_dir = self.dir / "plots"
        plot_files = sorted(plots_dir.glob("*.png")) if plots_dir.exists() else []

        # Group events by type
        plots = [e for e in events if e["event"] == "plot_saved"]
        exports = [e for e in events if e["event"] == "ometiff_saved"]
        loads = [e for e in events if e["event"] == "volume_loaded"]
        # inputs chosen in LOAD DATA and files written by an export panel
        # (morphisto_io.open_results / ExportPanel)
        chosen = [(e["ts"], k, v) for e in events if e["event"] == "inputs"
                  for k, v in (e.get("files") or {}).items()]
        written = [(e["ts"], row) for e in events if e["event"] == "export"
                   for row in (e.get("files") or []) if isinstance(row, dict)]
        unmix = [e for e in events if e["event"].startswith("unmixing_")]
        widgets = [e for e in events if e["event"] == "widget_action"]
        errors = [e for e in events if e["event"] in ("error", "cell_error")]

        # Notebook summary stats
        n_events = len(events)
        first_ts = events[0]["ts"] if events else "-"
        last_ts = events[-1]["ts"] if events else "-"

        # Build HTML
        html_parts = [_HTML_HEAD.format(
            title=f"MORPHISTO run record -- {self.notebook_name}",
            css=SUMMARY_CSS,
            notebook=html.escape(self.notebook_name),
            heading=html.escape(_title(self.notebook_name)),
            generated=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            user=html.escape(getpass.getuser()),
            machine=html.escape(platform.node()),
            n_events=n_events,
            first_ts=first_ts,
            last_ts=last_ts,
        )]

        html_parts.append(summary_html(events, self.notebook_name))

        # Section: inputs chosen in LOAD DATA
        if chosen:
            html_parts.append("<section><h2>Inputs chosen</h2><table class='wide'>")
            html_parts.append("<tr><th>Time</th><th>Input</th><th>File</th></tr>")
            for ts, k, v in chosen:
                html_parts.append(
                    f"<tr><td>{ts}</td><td>{html.escape(str(k))}</td>"
                    f"<td><code>{html.escape(str(v))}</code></td></tr>")
            html_parts.append("</table></section>")

        # Section: files written by the export
        if written:
            html_parts.append("<section><h2>Files written</h2><table class='wide'>")
            html_parts.append("<tr><th>Time</th><th>What</th><th>File</th><th>Size</th></tr>")
            for ts, row in written:
                size = row.get("bytes")
                size = f"{size / 1e6:.1f} MB" if isinstance(size, (int, float)) else ""
                html_parts.append(
                    f"<tr><td>{ts}</td><td>{html.escape(str(row.get('label', '')))}</td>"
                    f"<td><code>{html.escape(str(row.get('path', '')))}</code></td>"
                    f"<td>{size}</td></tr>")
            html_parts.append("</table></section>")

        # Section: inputs (file_loaded events)
        if loads:
            html_parts.append("<section><h2>Inputs</h2><table class='wide'>")
            html_parts.append("<tr><th>Time</th><th>File</th><th>Shape</th><th>Level</th></tr>")
            for e in loads:
                a = e.get("args", {})
                r = e.get("result", {})
                html_parts.append(
                    f"<tr><td>{e['ts']}</td>"
                    f"<td><code>{html.escape(str(a.get('path','')))}</code></td>"
                    f"<td>{r.get('shape','')}</td>"
                    f"<td>{a.get('level','')}</td></tr>"
                )
            html_parts.append("</table></section>")

        # Section: parameters (widget actions)
        if widgets:
            html_parts.append("<section><h2>User Actions / Parameters</h2>")
            for e in widgets:
                params = e.get("params", {})
                html_parts.append(f"<div class='action'>")
                html_parts.append(
                    f"<div class='action-header'>{e['ts']} &mdash; "
                    f"<b>{html.escape(str(e.get('action','?')))}</b></div>")
                if params:
                    html_parts.append("<table class='kv'>")
                    for k, v in params.items():
                        html_parts.append(
                            f"<tr><th>{html.escape(str(k))}</th>"
                            f"<td>{html.escape(str(v))}</td></tr>")
                    html_parts.append("</table>")
                html_parts.append("</div>")
            html_parts.append("</section>")

        # Section: outputs
        if exports:
            html_parts.append("<section><h2>Outputs</h2><table class='wide'>")
            html_parts.append("<tr><th>Time</th><th>File</th><th>Shape</th><th>Channels</th></tr>")
            for e in exports:
                a = e.get("args", {})
                html_parts.append(
                    f"<tr><td>{e['ts']}</td>"
                    f"<td><code>{html.escape(str(a.get('path','')))}</code></td>"
                    f"<td>{a.get('shape','')}</td>"
                    f"<td>{html.escape(str(a.get('channels','')))}</td></tr>"
                )
            html_parts.append("</table></section>")

        # Section: plot gallery
        if plot_files:
            html_parts.append("<section><h2>Plots</h2><div class='gallery'>")
            for p in plot_files:
                try:
                    rel = p.relative_to(self.dir)
                except ValueError:
                    rel = p
                html_parts.append(
                    f"<figure><a href='{rel}'>"
                    f"<img src='{rel}' loading='lazy'/></a>"
                    f"<figcaption>{html.escape(p.name)}</figcaption></figure>"
                )
            html_parts.append("</div></section>")

        # Section: errors
        if errors:
            html_parts.append("<section><h2>Errors</h2><table class='wide'>")
            html_parts.append("<tr><th>Time</th><th>Function</th><th>Error</th></tr>")
            for e in errors:
                html_parts.append(
                    f"<tr><td>{e['ts']}</td>"
                    f"<td><code>{html.escape(str(e.get('function') or e.get('cell') or ''))}</code></td>"
                    f"<td>{html.escape(str(e.get('error_type','')))}: "
                    f"{html.escape(str(e.get('error_msg','')))}</td></tr>"
                )
            html_parts.append("</table></section>")

        # Section: pipeline summary
        html_parts.append("<section><h2>Event counts</h2><table class='kv'>")
        html_parts.append(f"<tr><th>Notebook</th><td>{html.escape(self.notebook_name)}</td></tr>")
        html_parts.append(f"<tr><th>Events recorded</th><td>{n_events}</td></tr>")
        html_parts.append(f"<tr><th>Plots saved</th><td>{len(plots)}</td></tr>")
        html_parts.append(f"<tr><th>Files exported</th><td>{len(exports) + len(written)}</td></tr>")
        html_parts.append(f"<tr><th>Inputs chosen</th><td>{len(chosen)}</td></tr>")
        html_parts.append(f"<tr><th>Volumes loaded</th><td>{len(loads)}</td></tr>")
        html_parts.append(f"<tr><th>Unmixing runs</th><td>{len(unmix)}</td></tr>")
        html_parts.append(f"<tr><th>Widget actions</th><td>{len(widgets)}</td></tr>")
        html_parts.append(f"<tr><th>Errors</th><td>{len(errors)}</td></tr>")
        html_parts.append("</table></section>")

        # Section: full event log (collapsible)
        html_parts.append(
            "<section><h2>Full Event Log</h2>"
            "<details><summary>Show all events ({} entries)</summary>"
            "<pre class='log'>".format(n_events)
        )
        for e in events:
            html_parts.append(html.escape(json.dumps(e, default=str)))
            html_parts.append("\n")
        html_parts.append("</pre></details></section>")

        html_parts.append(_HTML_FOOT)

        with open(self.report_path, "w", encoding="utf-8") as f:
            f.write("".join(html_parts))

        if not quiet:
            print(f"Report saved: {self.report_path}")
        if open_in_browser:
            import webbrowser
            webbrowser.open(self.report_path.as_uri())
        return self.report_path

    # ---- factory ----

    @classmethod
    def create(cls, notebook_name: str, output_dir: Path) -> "Audit":
        """Create an Audit and register it as the current singleton."""
        global _CURRENT_AUDIT
        _CURRENT_AUDIT = cls(notebook_name, output_dir)
        builtins.MORPHISTO_AUDIT = _CURRENT_AUDIT
        return _CURRENT_AUDIT

    @classmethod
    def current(cls) -> Optional["Audit"]:
        """Return the active audit (or None)."""
        return _CURRENT_AUDIT


# -- Decorator ---------------------------------------------------------------

def audited(step: str) -> Callable:
    """Decorator: log a function call to the active audit if any.

    Use sparingly -- the auto-installed hooks already cover most operations.
    Wrap a function only when you want a custom step name.
    """
    def deco(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            audit = Audit.current()
            t0 = time.time()
            try:
                result = fn(*args, **kwargs)
                if audit is not None:
                    audit.log_event(
                        step,
                        function=f"{fn.__module__}.{fn.__name__}",
                        duration_s=round(time.time() - t0, 2),
                    )
                return result
            except Exception as exc:
                if audit is not None:
                    audit.log_event(
                        "error",
                        function=f"{fn.__module__}.{fn.__name__}",
                        error_type=type(exc).__name__,
                        error_msg=str(exc)[:500],
                    )
                raise
        return wrapper
    return deco


# -- HTML template -----------------------------------------------------------

_HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #222;
    background: #fafafa;
    max-width: 1100px;
    margin: 30px auto;
    padding: 0 25px;
    line-height: 1.45;
  }}
  h1 {{ border-bottom: 2px solid #444; padding-bottom: 8px; }}
  h2 {{ color: #335; margin-top: 36px; border-bottom: 1px solid #ccd; padding-bottom: 4px; }}
  .meta {{ color: #777; font-size: 0.9em; margin-bottom: 24px; }}
  section {{ margin-bottom: 24px; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 8px; font-size: 0.92em; }}
  table.kv {{ width: auto; }}
  table.kv th {{ text-align: left; padding: 4px 12px 4px 0; color: #557; font-weight: 600; }}
  table.kv td {{ padding: 4px 0; }}
  table.wide th, table.wide td {{
    border-bottom: 1px solid #ddd;
    padding: 6px 10px;
    text-align: left;
  }}
  table.wide th {{ background: #eef; color: #335; }}
  table.wide tr:hover {{ background: #f5f5fa; }}
  code {{
    font-family: "JetBrains Mono", "Consolas", monospace;
    font-size: 0.88em;
    background: #eef;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  .gallery {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 14px;
  }}
  .gallery figure {{
    margin: 0;
    background: white;
    padding: 6px;
    border: 1px solid #ddd;
    border-radius: 4px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
  }}
  .gallery img {{
    width: 100%;
    height: 200px;
    object-fit: contain;
    background: #f0f0f0;
  }}
  .gallery figcaption {{
    font-size: 0.78em;
    color: #555;
    margin-top: 4px;
    word-break: break-all;
  }}
  .action {{
    background: white;
    border-left: 3px solid #557;
    padding: 8px 14px;
    margin-bottom: 8px;
    border-radius: 0 4px 4px 0;
  }}
  .action-header {{ color: #557; }}
  pre.log {{
    background: #1e1e1e;
    color: #d4d4d4;
    padding: 14px;
    border-radius: 4px;
    overflow-x: auto;
    font-size: 0.78em;
    max-height: 500px;
  }}
  details summary {{
    cursor: pointer;
    color: #557;
    font-weight: 600;
    padding: 6px 0;
  }}
{css}
</style>
</head>
<body>
<h1>MORPHISTO run record &mdash; {heading}</h1>
<div class="meta">
  <b>{notebook}</b> &mdash; kept up to date automatically; last written {generated}<br>
  user: {user} &middot; machine: {machine} &middot; events: {n_events}<br>
  session: {first_ts} &rarr; {last_ts}
</div>
"""

_HTML_FOOT = """
</body>
</html>
"""


def _title(notebook: str) -> str:
    from morphisto_summary import title
    return title(notebook)


def _cell_label(source: str) -> str:
    """A cell in a few words: its first line, comment marks off."""
    for line in (source or "").splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            return line if len(line) <= 70 else line[:67] + "..."
    return "(empty cell)"


def _install_cell_hook() -> None:
    """Record an error raised by a notebook cell (once per kernel)."""
    global _CELL_HOOK_INSTALLED
    if _CELL_HOOK_INSTALLED:
        return
    try:
        from IPython import get_ipython
        ip = get_ipython()
    except Exception:
        return
    if ip is None:
        return

    def _post_run_cell(result) -> None:
        err = getattr(result, "error_in_exec", None) or getattr(result, "error_before_exec", None)
        audit = Audit.current()
        if err is None or audit is None:
            return
        raw = getattr(getattr(result, "info", None), "raw_cell", "") or ""
        audit.log_event("cell_error", cell=_cell_label(raw), error_type=type(err).__name__,
                        error_msg=str(err)[:500])

    ip.events.register("post_run_cell", _post_run_cell)
    _CELL_HOOK_INSTALLED = True
