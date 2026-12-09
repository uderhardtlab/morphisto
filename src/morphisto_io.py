"""
src/morphisto_io.py
What every pipeline notebook (A-J) does the same way:

- **Inputs** -- :class:`Remembered` fills the file rows of LOAD DATA with the
  files of the last successful load (where an earlier step's newest output
  has not filled them already) and stores them again at the next load.
- **Results folder** -- :func:`open_results` makes ``<data folder>/<notebook>/``
  the results folder once the input is chosen, starts the run record there
  and prints where everything is.
- **Export** -- :class:`ExportPanel` lists the files an export writes (marked
  when they exist), takes an addition to their names and never replaces a
  file without asking (:class:`AskName`).
- **Run record** -- loads and exports are logged to ``audit.jsonl`` in the
  results folder; :func:`run_record` writes ``report.html`` and shows what
  the notebook read and wrote.
- **Notebook lock** -- :func:`lock_button` makes the ``.ipynb`` read-only on
  disk, so no save (by hand, autosave, a script) can overwrite it.
- **Print style** -- :func:`line`: one aligned status line per message.
"""

from __future__ import annotations

import html
import itertools
import json
import os
import re
import stat
import time
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import ipywidgets as widgets
from IPython.display import display

import morphisto_widgets as mw

_ST = {'description_width': '130px'}
INDENT = ' ' * 13                # continuation lines under line()'s text


def _lay(w: str = '240px') -> widgets.Layout:
    return widgets.Layout(width=w)


def line(name: str, text: object = '') -> None:
    """Print one aligned status line, ``name       : text``."""
    print(f'{name:<10} : {text}')


def size_text(n_bytes: float) -> str:
    """``812 B``, ``4.2 MB``, ``1.31 GB``."""
    n = float(n_bytes)
    for unit in ('B', 'kB', 'MB', 'GB', 'TB'):
        if n < 1000 or unit == 'TB':
            return f'{n:.0f} {unit}' if unit == 'B' or n >= 100 else f'{n:.1f} {unit}'
        n /= 1000


# ----------------------------------------------------------------------------
# Run record (audit)
# ----------------------------------------------------------------------------

def current_audit():
    """The notebook's run record (:class:`morphisto_audit.Audit`), or None
    before LOAD DATA has chosen the results folder."""
    try:
        from morphisto_audit import Audit
    except Exception:
        return None
    return Audit.current()


def record(event: str, **data) -> None:
    """Add *event* to the run record (nothing before the record exists)."""
    audit = current_audit()
    if audit is not None:
        audit.log_event(event, **data)


def file_rows(files: Mapping[str, object]) -> List[Dict]:
    """``{label: path}`` as the run record keeps written files: label, path
    and size in bytes (None for a folder or a missing file)."""
    rows = []
    for label, p in files.items():
        p = Path(str(p))
        rows.append({'label': str(label), 'path': str(p),
                     'bytes': p.stat().st_size if p.is_file() else None})
    return rows


def run_record(open_in_browser: bool = False) -> Optional[Path]:
    """Show the run record of this notebook: the steps of the latest run,
    what it read and wrote.  ``report.html`` in the results folder is kept
    up to date by itself (after every step); this writes it once more."""
    from morphisto_summary import summary_lines

    audit = current_audit()
    if audit is None:
        line('Run record', 'none yet -- it starts when LOAD DATA picks the input')
        return None
    path = audit.render_html_report(open_in_browser=open_in_browser, quiet=True)
    inputs = [e for e in audit.events if e.get('event') == 'inputs']
    exports = [e for e in audit.events if e.get('event') == 'export']
    errors = [e for e in audit.events if e.get('event') in ('error', 'cell_error')
              or (e.get('event') == 'action' and e.get('error'))]
    line('Run record', f'{path}  (kept up to date automatically)')
    steps = summary_lines(audit.events)
    if steps:
        line('Steps', steps[0])
        for text in steps[1:]:
            print(f'{INDENT}{text.strip()}')
    if inputs:
        last = inputs[-1]
        files = last.get('files') or {}
        line('Inputs', f"{last.get('ts', '')}")
        for k, v in files.items():
            print(f'{INDENT}{k}: {v}')
    else:
        line('Inputs', 'none recorded')
    if exports:
        n = sum(len(e.get('files') or []) for e in exports)
        line('Written', f'{n} file(s) in {len(exports)} export(s); the last:')
        for row in exports[-1].get('files') or []:
            size = f"  ({size_text(row['bytes'])})" if row.get('bytes') is not None else ''
            print(f"{INDENT}{Path(row['path']).name}{size}")
    else:
        line('Written', 'nothing exported yet')
    if errors:
        line('Errors', f'{len(errors)} (see the report)')
    return path


# ----------------------------------------------------------------------------
# Inputs and the results folder
# ----------------------------------------------------------------------------

def _looks_like_path(value: str) -> bool:
    return bool(re.search(r'[\\/]|^[A-Za-z]:', value))


class Remembered:
    """Inputs of a notebook remembered between sessions, in
    ``src/<name>_inputs.json``.

    :meth:`fill` puts the values of the last successful load into the
    widgets that are still blank -- what an earlier step's newest output
    filled in keeps precedence -- and skips files that no longer exist;
    :meth:`save` stores the current values (call it once a load succeeded).
    """

    def __init__(self, name: str, fields: Mapping[str, widgets.ValueWidget]) -> None:
        self.path = mw._DEFAULTS_DIR / f'{name}_inputs.json'
        self.fields = dict(fields)

    def read(self) -> Dict:
        try:
            return json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return {}

    def fill(self) -> int:
        """Fill blank fields from the last load; returns how many."""
        n = 0
        for key, value in self.read().items():
            w = self.fields.get(key)
            if w is None:
                continue
            if isinstance(w, (widgets.Text, widgets.Textarea)) and w.value.strip():
                continue                           # pre-filled: keep it
            if isinstance(value, str) and value.strip() and _looks_like_path(value) \
                    and not Path(value).exists():
                continue                           # moved or deleted since
            try:
                w.value = value
                n += 1
            except Exception:
                pass
        return n

    def save(self) -> Path:
        data = {}
        for key, w in self.fields.items():
            value = w.value
            try:
                json.dumps(value)
            except (TypeError, ValueError):
                value = str(value)
            data[key] = value
        self.path.write_text(json.dumps(data, indent=2), encoding='utf-8')
        return self.path


def open_results(notebook: str, input_path, inputs: Optional[Mapping[str, object]] = None
                 ) -> Path:
    """Make ``<data folder of input_path>/<notebook>/`` the results folder.

    Moves the workspace to the input's data folder, creates the results
    folder, starts the run record there (``audit.jsonl``), records *inputs*
    (``{name: path}``, default the input itself) and prints ``Workspace`` and
    ``Results`` lines.

    Returns
    -------
    Path
        The results folder.
    """
    import workspace

    if not str(input_path).strip():
        raise ValueError('choose the input file first (Browse in LOAD DATA)')
    out = workspace.setup_notebook(notebook, input_path)
    files = {k: str(v) for k, v in (inputs or {'input': input_path}).items()
             if v is not None and str(v).strip()}
    record('inputs', files=files)
    return out


def results_dir() -> Path:
    """The notebook's results folder (created on demand)."""
    import workspace
    return workspace.notebook_output_dir()


# ----------------------------------------------------------------------------
# Output names: never replace a file without asking
# ----------------------------------------------------------------------------

def clean_addition(text: str) -> str:
    """*text* usable inside a file name: runs of other characters than
    letters, digits, ``_ + -`` become ``-``; separators at the ends go."""
    return re.sub(r'[^A-Za-z0-9_+-]+', '-', str(text)).strip('-_ ')


def with_addition(path, addition: str) -> Path:
    """*path* with ``_<addition>`` before its extension (unchanged when
    nothing is left of *addition*, see :func:`clean_addition`).  Double
    extensions (``.ome.tiff``, ``.recipe.json``) stay together."""
    path = Path(path)
    add = clean_addition(addition)
    if not add:
        return path
    name = path.name
    m = re.match(r'^(.*?)((?:\.(?:ome|recipe|audit))?\.[A-Za-z0-9]+)$', name)
    stem, ext = (m.group(1), m.group(2)) if m and m.group(1) else (name, '')
    return path.with_name(f'{stem}_{add}{ext}')


def join_additions(*parts: str) -> str:
    return '_'.join(p for p in (clean_addition(x) for x in parts) if p)


def free_addition(paths: Sequence, base: str) -> str:
    """*base*, else *base*-2, -3, ...: the first addition that names no
    existing file for any of *paths*."""
    base = clean_addition(base) or 'new'
    for k in itertools.count(1):
        add = base if k == 1 else f'{base}-{k}'
        if not any(with_addition(p, add).exists() for p in paths):
            return add


class AskName:
    """The question shown when a write would replace existing files: write
    under names with an addition (a free one suggested), overwrite, or
    cancel.  :meth:`ask` shows it; the choice calls ``write(addition)``
    (``''`` = overwrite)."""

    def __init__(self, out: widgets.Output) -> None:
        self.note = widgets.HTML()
        self.w_add = widgets.Text(description='Add to file name:', style=_ST,
                                  layout=_lay('380px'))
        self.result = widgets.HTML()
        self.btn_new = mw.action_button('Write as new file', width='170px')
        self.btn_over = mw.action_button('Overwrite', style='danger', width='120px')
        self.btn_cancel = mw.action_button('Cancel', style='', width='100px')
        self.box = widgets.VBox(
            [self.note, widgets.HBox([self.w_add, self.result]),
             widgets.HBox([self.btn_new, self.btn_over, self.btn_cancel])],
            layout=widgets.Layout(display='none', border='1px solid #e0a040',
                                  padding='4px 8px', margin='4px 0'))
        self._paths: List[Path] = []
        self._write = None
        self._preview = None
        self.w_add.observe(lambda _: self._sync(), names='value')
        self.btn_new.on_click(mw.handler(out, self.btn_new, busy='writing...')(self.write_new))
        self.btn_over.on_click(mw.handler(out, self.btn_over, busy='writing...')(self.overwrite))
        self.btn_cancel.on_click(mw.handler(out, self.btn_cancel)(self.cancel))

    def ask(self, paths: Sequence, suggestion: str, write,
            preview: Optional[Callable[[str], Sequence]] = None) -> None:
        """Ask about *paths*, of which some exist; *write(addition)* writes.

        *preview(addition)* names the files written with *addition* (default:
        *paths* with it before their extension, :func:`with_addition`) -- the
        name shown, the free suggestion and the 'exists too' check use it.
        """
        from ims_writer import read_geometry

        self._paths, self._write = [Path(p) for p in paths], write
        self._preview = preview
        existing = [p for p in self._paths if p.exists()]
        if len(self._paths) == 1:
            p = existing[0]
            names = []
            if p.suffix.lower() == '.ims':
                try:
                    names = read_geometry(p).channel_names
                except Exception:                # e.g. left by an interrupted run
                    names = []
            when = time.strftime('%Y-%m-%d %H:%M', time.localtime(p.stat().st_mtime))
            what = f"holds {', '.join(names)}, " if names else ''
            text = f'<b>{html.escape(p.name)}</b> exists ({html.escape(what)}written {when})'
        else:
            text = (f'{len(existing)} of {len(self._paths)} outputs exist: '
                    + html.escape(', '.join(p.name for p in existing[:3]))
                    + (', ...' if len(existing) > 3 else ''))
        self.note.value = (f'<span style="color:#b35c00">{text}. Add to the file name to '
                           'keep it, or overwrite it.</span>')
        self.w_add.value = self._free(suggestion)
        self._sync()
        self.box.layout.display = 'flex'

    def _named(self, addition: str) -> List[Path]:
        """The files written with *addition*."""
        if self._preview is not None:
            return [Path(p) for p in self._preview(addition)]
        return [with_addition(p, addition) for p in self._paths]

    def _free(self, base: str) -> str:
        """*base*, else *base*-2, -3, ...: the first addition naming no
        existing file."""
        base = clean_addition(base) or 'new'
        for k in itertools.count(1):
            add = base if k == 1 else f'{base}-{k}'
            if not any(p.exists() for p in self._named(add)):
                return add

    def _sync(self) -> None:
        if not self._paths:
            return
        add = clean_addition(self.w_add.value)
        new = self._named(add) if add else list(self._paths)
        taken = bool(add) and any(p.exists() for p in new)
        more = f' (+{len(new) - 1} more)' if len(new) > 1 else ''
        self.result.value = ('<span style="color:#666;font-size:12px">' + (
            f'-> {html.escape(new[0].name)}{more}' if add else 'type an addition')
            + ('</span> <span style="color:#b35c00">exists too</span>' if taken else '</span>'))
        self.btn_new.disabled = not add or taken

    def hide(self) -> None:
        self.box.layout.display = 'none'

    def _choose(self, addition: str) -> None:
        self.hide()
        self._write(addition)

    def write_new(self, _=None) -> None:
        self._choose(clean_addition(self.w_add.value))

    def overwrite(self, _=None) -> None:
        self._choose('')

    def cancel(self, _=None) -> None:
        self.hide()
        print('nothing written')


def guarded_write(paths: Sequence, write: Callable[[str], object], ask: AskName,
                  suggestion: str = 'new') -> bool:
    """Call ``write('')`` when none of *paths* exists; otherwise let *ask*
    ask (``write(addition)`` follows the choice).  True when written now."""
    if not any(Path(p).exists() for p in paths):
        write('')
        return True
    ask.ask(paths, suggestion, write)
    print('the output exists: add to its name below, or overwrite it')
    return False


# ----------------------------------------------------------------------------
# Export
# ----------------------------------------------------------------------------

class ExportPanel:
    """The EXPORT step of a notebook.

    Shows the results folder and the files the export writes (marked when
    they exist), an addition to their names and one button.  When a planned
    file exists, :class:`AskName` asks: write under names with an addition
    (a free one suggested), overwrite, or cancel -- nothing is replaced
    silently.  The files written are listed and logged in the run record.

    Parameters
    ----------
    plan : callable
        ``plan(addition) -> {label: path}``: the files the export writes
        with *addition* in their names (:func:`with_addition`; ``''`` = none).
        Raise an exception with a message when there is nothing to export
        yet -- the panel shows the message.
    write : callable
        ``write(paths)`` writes exactly those files (*paths* as *plan*
        returned them); it may return ``{label: path}`` of further files.
    options : sequence of widgets
        Choices shown above the file list (what to export); the list
        follows them.
    settings : callable, optional
        ``settings() -> dict``, recorded with the export.
    suggestion : str or callable
        Addition suggested when files exist.
    label : str
        Button label.
    """

    def __init__(self, plan: Callable[[str], Mapping[str, object]],
                 write: Callable[[Dict[str, Path]], Optional[Mapping[str, object]]],
                 options: Sequence[widgets.Widget] = (),
                 settings: Optional[Callable[[], Dict]] = None,
                 suggestion='new', label: str = 'Export') -> None:
        self._plan_fn, self._write_fn = plan, write
        self.options = list(options)
        self.settings = settings
        self.suggestion = suggestion
        self.w_add = widgets.Text(description='Add to names:', placeholder='optional, e.g. v2',
                                  style=_ST, layout=_lay('380px'))
        self.files = widgets.HTML()
        self.btn = mw.render_button(label)
        self.out = mw.output_area()
        self.ask = AskName(self.out)
        self.written: Dict[str, Path] = {}
        for w in self.options:
            if hasattr(w, 'value'):
                w.observe(lambda _: self.refresh(), names='value')
        self.w_add.observe(lambda _: self.refresh(), names='value')
        self.btn.on_click(mw.handler(self.out, self.btn, busy='writing...')(self.export))

    def plan(self, addition: Optional[str] = None) -> Dict[str, Path]:
        add = clean_addition(self.w_add.value) if addition is None else addition
        return {str(k): Path(str(v)) for k, v in dict(self._plan_fn(add)).items()}

    def refresh(self) -> None:
        """Show the planned files (or why there are none)."""
        self.ask.hide()
        try:
            paths = self.plan()
        except Exception as exc:
            self.files.value = (f'<span style="color:#b35c00">{html.escape(str(exc))}</span>')
            return
        if not paths:
            self.files.value = '<span style="color:#666"><i>nothing selected</i></span>'
            return
        folders = {p.parent for p in paths.values()}
        folder = folders.pop() if len(folders) == 1 else None
        rows = []
        for label, p in paths.items():
            name = p.name if folder else str(p)
            exists = ('<span style="color:#b35c00">exists</span>' if p.exists() else
                      '<span style="color:#3a7d44">new</span>')
            rows.append(f'<tr><td style="color:#666;padding-right:14px">{html.escape(label)}'
                        f'</td><td><code>{html.escape(name)}</code></td>'
                        f'<td style="padding-left:14px">{exists}</td></tr>')
        head = (f'<div style="color:#666;font-size:12px">into <code>{html.escape(str(folder))}'
                '</code></div>' if folder else '')
        self.files.value = head + '<table style="font-size:12px">' + ''.join(rows) + '</table>'

    def export(self, _=None) -> None:
        add = clean_addition(self.w_add.value)
        paths = self.plan(add)
        if not paths:
            print('nothing selected to export')
            return
        existing = [p for p in paths.values() if p.exists()]
        if not existing:
            self._write(add)
            return
        sugg = self.suggestion() if callable(self.suggestion) else self.suggestion
        self.ask.ask(list(paths.values()), sugg,
                     lambda more: self._write(join_additions(add, more) if more else add),
                     preview=lambda more: list(self.plan(
                         join_additions(add, more) if more else add).values()))
        print(f'{len(existing)} of {len(paths)} file(s) exist: add to their names below, '
              'or overwrite them')

    def _write(self, add: str) -> None:
        paths = self.plan(add)
        t0 = time.time()
        extra = self._write_fn(dict(paths)) or {}
        written = {**paths, **{str(k): Path(str(v)) for k, v in dict(extra).items()}}
        written = {k: p for k, p in written.items() if p.exists()}
        seconds = time.time() - t0
        self.written = written
        folders = {p.parent for p in written.values()}
        where = f' -> {folders.pop()}' if len(folders) == 1 else ''
        line('Written', f'{len(written)} file(s) in {mw.format_duration(seconds)}{where}')
        for p in written.values():
            size = f'  ({size_text(p.stat().st_size)})' if p.is_file() else ''
            print(f'{INDENT}{p.name if where else p}{size}')
        settings = {}
        if self.settings is not None:
            try:
                settings = self.settings()
            except Exception as exc:              # the export stands; say why
                settings = {'error': f'{type(exc).__name__}: {exc}'}
        record('export', files=file_rows(written), settings=settings,
               seconds=round(seconds, 1))
        self.refresh()

    @property
    def widget(self) -> widgets.VBox:
        return widgets.VBox([*self.options, self.files,
                             widgets.HBox([self.w_add, self.btn]), self.ask.box, self.out])

    def display(self) -> None:
        self.refresh()
        display(self.widget)


# ----------------------------------------------------------------------------
# Notebook lock
# ----------------------------------------------------------------------------

def notebook_file(name: Optional[str] = None) -> Optional[Path]:
    """The running notebook's ``.ipynb``: from the frontend (JupyterLab,
    VS Code), else ``<name>.ipynb`` in the working folder, ``notebooks/morphisto/``
    (the pipeline notebooks A-J) or ``notebooks/``."""
    candidates = [os.environ.get('JPY_SESSION_NAME')]
    try:
        candidates.append(get_ipython().user_ns.get('__vsc_ipynb_file__'))   # noqa: F821
    except Exception:
        pass
    if name:
        notebooks = Path(__file__).resolve().parents[1] / 'notebooks'
        candidates += [Path.cwd() / f'{name}.ipynb',
                       notebooks / 'morphisto' / f'{name}.ipynb',
                       notebooks / f'{name}.ipynb']
    for p in candidates:
        if p and str(p).endswith('.ipynb') and Path(p).is_file():
            return Path(p).resolve()
    return None


def is_locked(path: Path) -> bool:
    return not os.access(path, os.W_OK)


def set_locked(path: Path, on: bool) -> None:
    mode = path.stat().st_mode
    os.chmod(path, (mode & ~stat.S_IWRITE) if on else (mode | stat.S_IWRITE))


def lock_button(name: Optional[str] = None) -> Optional[widgets.ToggleButton]:
    """A toggle that makes the notebook file read-only on disk (every save
    then fails -- by hand, autosave or a script) or writable again.  None
    when the file cannot be found."""
    path = notebook_file(name)
    if path is None:
        return None
    btn = widgets.ToggleButton(value=is_locked(path), layout=_lay('190px'))

    def style():
        on = is_locked(path)
        btn.description = 'Locked (read-only)' if on else 'Unlocked'
        btn.icon = 'lock' if on else 'unlock'
        btn.button_style = 'danger' if on else ''
        btn.tooltip = (f'{path.name} is read-only: saving fails. Click to unlock.' if on else
                       f'Click to make {path.name} read-only, so no save overwrites it '
                       '(save your work first)')

    def toggle(change):
        try:
            set_locked(path, change['new'])
        except OSError as exc:
            print('Lock change failed:', exc)
        style()

    btn.observe(toggle, names='value')
    style()
    return btn
