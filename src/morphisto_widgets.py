"""MORPHISTO shared widget factory.

Provides consistent styling and helper functions for all pipeline notebooks.
Import this module instead of building widgets from scratch.

Usage::

    from morphisto_widgets import mw
    text, row = mw.file_row('Labels TIF:', pattern='*_labels.tif')
    mw.section('## 2. Segmentation')
    mw.save_defaults_button(widgets_dict, 'my_notebook')
"""

import functools
import re
import time
import json
import traceback
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import ipywidgets as widgets
from IPython.display import display, HTML

# ======================================================================
# Standard dimensions -- use these everywhere
# ======================================================================
LABEL_WIDTH = '100px'       # description_width for all widgets
SLIDER_WIDTH = '320px'      # sliders, dropdowns
FILE_WIDTH = '520px'        # file path text fields
BROWSE_WIDTH = '75px'       # browse buttons
BUTTON_WIDTH = '120px'      # action buttons
COLOR_WIDTH = '210px'       # color pickers
CHECKBOX_WIDTH = '220px'    # checkboxes

# Standard file type filters
TIF_TYPES = [('TIF files', '*.tif *.tiff'), ('All files', '*.*')]
IMS_TYPES = [('IMS files', '*.ims'), ('All files', '*.*')]
CSV_TYPES = [('CSV files', '*.csv'), ('All files', '*.*')]
H5AD_TYPES = [('H5AD files', '*.h5ad'), ('All files', '*.*')]
PT_TYPES = [('PyTorch', '*.pt *.pth'), ('All files', '*.*')]
ALL_TYPES = [('All files', '*.*')]

# Defaults directory
_DEFAULTS_DIR = Path(__file__).parent
_DOCS_DIR = Path(__file__).resolve().parents[1] / 'docs'


def _style(width=LABEL_WIDTH):
    """Standard description style."""
    return {'description_width': width}


def _layout(width=SLIDER_WIDTH):
    """Standard layout."""
    return widgets.Layout(width=width)


# ======================================================================
# File browsing
# ======================================================================

def _browse_file(text_widget, filetypes=None):
    """Open native file dialog and update text widget."""
    if filetypes is None:
        filetypes = ALL_TYPES
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askopenfilename(title='Select File', filetypes=filetypes)
    root.destroy()
    if path:
        text_widget.value = path


def _browse_files(text_widget, filetypes=None):
    """Open native multi-file dialog."""
    if filetypes is None:
        filetypes = ALL_TYPES
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    paths = filedialog.askopenfilenames(title='Select Files', filetypes=filetypes)
    root.destroy()
    if paths:
        text_widget.value = '\n'.join(paths)
        text_widget._paths = list(paths)


def _browse_dir(text_widget):
    """Open native directory dialog."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    path = filedialog.askdirectory(title='Select Directory')
    root.destroy()
    if path:
        text_widget.value = path


def file_row(label, default='', placeholder='', filetypes=None, width=FILE_WIDTH):
    """Create a file selection row: text field + browse button.

    Parameters
    ----------
    label : str
        Widget description label.
    default : str
        Default file path.
    placeholder : str
        Placeholder text.
    filetypes : list of tuples or None
        File type filters for the dialog.
    width : str
        Text field width.

    Returns
    -------
    text_widget : widgets.Text
        The text input (read .value for the path).
    row : widgets.HBox
        The combined row widget for display.
    """
    text = widgets.Text(
        value=default, placeholder=placeholder, description=label,
        style=_style(), layout=_layout(width))
    btn = widgets.Button(description='Browse', layout=_layout(BROWSE_WIDTH))
    btn.on_click(lambda _: _browse_file(text, filetypes))
    return text, widgets.HBox([text, btn])


def dir_row(label, default='', placeholder=''):
    """Create a directory selection row."""
    text = widgets.Text(
        value=default, placeholder=placeholder, description=label,
        style=_style(), layout=_layout(FILE_WIDTH))
    btn = widgets.Button(description='Browse', layout=_layout(BROWSE_WIDTH))
    btn.on_click(lambda _: _browse_dir(text))
    return text, widgets.HBox([text, btn])


def multi_file_row(label, default='', placeholder='', filetypes=None):
    """Create a multi-file selection row."""
    text = widgets.Textarea(
        value=default, placeholder=placeholder, description=label,
        style=_style(), layout=widgets.Layout(width=FILE_WIDTH, height='60px'),
        disabled=True)
    text._paths = []
    btn = widgets.Button(description='Browse', layout=_layout(BROWSE_WIDTH))
    btn.on_click(lambda _: _browse_files(text, filetypes))
    return text, widgets.HBox([text, btn])


# ======================================================================
# Auto-discovery of previous notebook outputs
# ======================================================================

def latest_file(directory, pattern):
    """Find the most recently modified file matching a glob pattern.

    Parameters
    ----------
    directory : str or Path
        Directory to search.
    pattern : str
        Glob pattern (e.g., '*_labels.tif').

    Returns
    -------
    str
        Path to the latest file, or '' if none found.
    """
    d = Path(directory)
    if not d.exists():
        return ''
    hits = sorted(d.glob(pattern), key=lambda p: p.stat().st_mtime)
    return str(hits[-1]) if hits else ''


# ======================================================================
# Standard widgets
# ======================================================================

def slider(label, value, min, max, step=1, **kwargs):
    """Create a standard slider (int or float based on step type)."""
    cls = widgets.FloatSlider if isinstance(step, float) else widgets.IntSlider
    return cls(value=value, min=min, max=max, step=step,
               description=label, style=_style(),
               layout=_layout(SLIDER_WIDTH), **kwargs)


def dropdown(label, options, value=None, **kwargs):
    """Create a standard dropdown."""
    kw = {'value': value} if value is not None else {}
    return widgets.Dropdown(
        options=options, description=label, style=_style(),
        layout=_layout(SLIDER_WIDTH), **kw, **kwargs)


def toggle(label, options, value=None, **kwargs):
    """Create a standard toggle buttons widget."""
    kw = {'value': value} if value is not None else {}
    return widgets.ToggleButtons(
        options=options, description=label, style=_style(), **kw, **kwargs)


def checkbox(label, value=False, **kwargs):
    """Create a standard checkbox."""
    return widgets.Checkbox(
        value=value, description=label, indent=False,
        layout=_layout(CHECKBOX_WIDTH), **kwargs)


def color_picker(label, value='#3498db', **kwargs):
    """Create a standard color picker."""
    return widgets.ColorPicker(
        value=value, description=label, style=_style(),
        layout=_layout(COLOR_WIDTH), **kwargs)


def text_input(label, value='', placeholder='', width=SLIDER_WIDTH, **kwargs):
    """Create a standard text input."""
    return widgets.Text(
        value=value, placeholder=placeholder, description=label,
        style=_style(), layout=_layout(width), **kwargs)


def int_input(label, value=0, **kwargs):
    """Create a standard integer input."""
    return widgets.IntText(
        value=value, description=label, style=_style(),
        layout=_layout('150px'), **kwargs)


def float_input(label, value=0.0, width='170px', **kwargs):
    """Create a standard float input."""
    return widgets.FloatText(
        value=value, description=label, style=_style(),
        layout=_layout(width), **kwargs)


# ======================================================================
# Action buttons
# ======================================================================

def action_button(label, style='primary', width=BUTTON_WIDTH, **kwargs):
    """Create a standard action button."""
    return widgets.Button(
        description=label, button_style=style,
        layout=_layout(width), **kwargs)


def render_button(label='Render', **kwargs):
    """Create a render/run button."""
    return action_button(label, style='primary', **kwargs)


def doc_buttons(docs):
    """Buttons that open HTML docs from ``docs/`` in the system browser.

    The kernel opens the file, so the buttons work in every notebook frontend;
    relative links in markdown cells do not (PyCharm resolves them against its
    own page, not the notebook folder).

    Parameters
    ----------
    docs : dict
        ``{button label: file name in docs/}``.

    Returns
    -------
    widgets.HBox
        One button per doc; a doc that does not exist gives a disabled button.
    """
    buttons = []
    for label, name in docs.items():
        path = _DOCS_DIR / name
        button = action_button(label, style='info', icon='book', tooltip=str(path))
        if path.is_file():
            button.on_click(lambda _, uri=path.as_uri(): webbrowser.open(uri))
        else:
            button.disabled = True
            button.tooltip = f'not found: {path}'
        buttons.append(button)
    return widgets.HBox(buttons)


def require(state, **prerequisites):
    """Assert that *state* holds every prerequisite, else raise a clear error.

    Notebook button handlers depend on state produced by earlier sections.
    When that state is missing (typically because the setup cell was re-run,
    or a section was skipped) a bare ``KeyError`` deep inside a handler is
    both cryptic and easy to miss.  This turns it into an actionable message.

    Parameters
    ----------
    state : dict
        The notebook's shared state dictionary.
    **prerequisites
        ``key='where it comes from'`` pairs, e.g.
        ``require(state, vox='section 1 (Inspect)')``.

    Raises
    ------
    RuntimeError
        If any key is absent from *state* or bound to None.
    """
    missing = [f'{k!r} -- run {where} first'
               for k, where in prerequisites.items() if state.get(k) is None]
    if missing:
        raise RuntimeError('Missing prerequisites:\n  ' + '\n  '.join(missing))


def handler(out, button=None, busy=None):
    """Decorate a button callback so it routes output and fails visibly.

    Wraps the callback in ``with out:`` (clearing it first) and catches every
    exception, printing the traceback into *out*.  When *button* is given it
    is disabled for the duration and, on failure, flipped to the ``danger``
    style with the exception text as its tooltip -- a signal that survives
    frontends which render ``Output`` widget content unreliably.

    Parameters
    ----------
    out : widgets.Output
        Output area that receives the callback's output.
    button : widgets.Button or None
        Button being wired, used for busy/error feedback.
    busy : str or None
        Temporary button label while the callback runs.

    Every call is a step of the run record (``action``: the button's label,
    how long it took, its error; see :func:`_record_action`).

    Returns
    -------
    callable
        Decorator suitable for ``btn.on_click``.
    """
    style = button.button_style if button is not None else ''

    def decorate(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            label = None
            if button is not None:
                label, button.disabled, button.button_style = (
                    button.description, True, style)
                button.tooltip = ''
                if busy:
                    button.description = busy
            name = label or _action_name(fn)
            audit, t0, error = _current_audit(), time.time(), None
            n0 = len(audit.events) if audit is not None else 0
            try:
                with out:
                    out.clear_output(wait=True)
                    try:
                        return fn(*args, **kwargs)
                    except Exception as exc:      # surfaced, never swallowed
                        traceback.print_exc()
                        error = f'{type(exc).__name__}: {exc}'
                        if button is not None:
                            button.button_style = 'danger'
                            button.tooltip = error
                        return None
            finally:
                if button is not None:
                    button.disabled = False
                    if busy:
                        button.description = label
                _record_action(name, audit, n0, time.time() - t0, error)
        return wrapped
    return decorate


def _current_audit():
    try:
        from morphisto_audit import Audit
    except Exception:
        return None
    return Audit.current()


def _action_name(fn) -> str:
    """A handler without a button: its function's name in words
    (``_on_compute_psf`` -> ``Compute psf``)."""
    name = getattr(fn, '__name__', '') or 'action'
    name = re.sub(r'^_*(on_)?', '', name).replace('_', ' ').strip() or 'action'
    return name[:1].upper() + name[1:]


def _record_action(name, before, n0, seconds, error) -> None:
    """The click as a step of the run record: *name*, its duration, its
    error, and how many events it recorded itself (``inner``: the summary
    then tells those instead).  Never raises."""
    try:
        audit = _current_audit()
        if audit is None:
            return
        inner = len(audit.events) - n0 if audit is before else len(audit.events)
        data = {'label': str(name).strip(), 'seconds': round(seconds, 1), 'inner': inner}
        if error:
            data['error'] = error[:300]
        audit.log_event('action', **data)
    except Exception:
        pass


# ======================================================================
# Defaults save/load
# ======================================================================

def save_defaults_button(widget_dict, notebook_name):
    """Create a 'Set as default' button that saves widget values.

    Parameters
    ----------
    widget_dict : dict
        {param_name: widget} mapping.
    notebook_name : str
        Used for the defaults filename: ``{notebook_name}_defaults.json``.

    Returns
    -------
    button : widgets.Button
    """
    defaults_path = _DEFAULTS_DIR / f'{notebook_name}_defaults.json'

    btn = widgets.Button(
        description='Set as default', button_style='success',
        icon='save', layout=_layout('160px'),
        tooltip='Save current settings as defaults')

    def _save(_):
        data = {}
        for key, w in widget_dict.items():
            val = w.value
            # Ensure JSON-serializable
            try:
                json.dumps(val)
                data[key] = val
            except (TypeError, ValueError):
                data[key] = str(val)
        with open(defaults_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f'Defaults saved to {defaults_path.name}')

    btn.on_click(_save)
    return btn


def load_defaults(widget_dict, notebook_name):
    """Load saved defaults into widgets.

    Parameters
    ----------
    widget_dict : dict
        {param_name: widget} mapping.
    notebook_name : str
        Matches the name used in ``save_defaults_button``.

    Returns
    -------
    bool
        True if defaults were loaded.
    """
    defaults_path = _DEFAULTS_DIR / f'{notebook_name}_defaults.json'
    if not defaults_path.exists():
        return False
    with open(defaults_path) as f:
        data = json.load(f)
    applied = 0
    for key, w in widget_dict.items():
        if key in data:
            try:
                w.value = data[key]
                applied += 1
            except Exception:
                pass
    if applied:
        print(f'Loaded {applied} defaults from {defaults_path.name}')
    return applied > 0


# ======================================================================
# Conditional enabling (grey out parameters not needed for a mode)
# ======================================================================

def enable_when(controller, mapping):
    """Grey out widgets whose parameters do not apply to the current mode.

    Observes *controller* and toggles ``disabled`` on each mapped widget
    whenever its value changes; also applies the state immediately.

    Parameters
    ----------
    controller : ipywidgets widget
        The mode-selecting widget (toggle, dropdown, checkbox, ...).
    mapping : dict
        ``{widget: predicate}`` where ``predicate(controller_value)``
        returns True when the widget should be ENABLED.

    Examples
    --------
    >>> enable_when(w_method, {w_attachment: lambda v: v == 'tvl1'})
    >>> enable_when(w_use_mask, {w_mask_pct: bool})
    """
    def _apply(_change=None):
        value = controller.value
        for w, predicate in mapping.items():
            w.disabled = not bool(predicate(value))

    controller.observe(_apply, names='value')
    _apply()


# ======================================================================
# Parameter help: hover tooltips and a collapsed guide table
# ======================================================================
#
# Help entries are objects with ``label``, ``what`` and either ``higher`` /
# ``lower`` (numeric parameters) or ``options`` (choices, switches, lists);
# see ``chalign.param_help.Param``.

def _tooltip_text(entry):
    if entry.options:
        return f'{entry.what}\n{entry.options}'
    return f'{entry.what}\nHigher: {entry.higher}\nLower: {entry.lower}'


def set_tooltips(widget_map, entries):
    """Put each parameter's help text on its widget as hover tooltip.

    Parameters
    ----------
    widget_map : dict
        ``{key: widget}``, e.g. a section's defaults map.
    entries : dict
        ``{key: help entry}``; may hold more keys than *widget_map*.

    Raises
    ------
    KeyError
        When a widget has no entry -- every parameter must be explained.
    """
    for key, w in widget_map.items():
        if key not in entries:
            raise KeyError(f'no help entry for parameter {key!r}')
        text = _tooltip_text(entries[key])
        if w.has_trait('tooltip'):
            w.tooltip = text
        else:                                   # ipywidgets 7
            w.description_tooltip = text


def param_guide(entries, title='Parameter guide'):
    """Collapsed table of what each parameter does and what changing it does.

    Parameters
    ----------
    entries : dict
        ``{key: help entry}`` in display order.
    title : str
        Accordion title.

    Returns
    -------
    widgets.Accordion
        One row per entry: parameter, what it does, effect of raising and of
        lowering it (or its options, across both columns).
    """
    import html

    cell = 'padding:3px 8px;border-top:1px solid #ddd;vertical-align:top;text-align:left'
    head = ''.join(f'<th style="{cell}">{h}</th>'
                   for h in ('Parameter', 'What it does', 'Higher', 'Lower'))
    rows = []
    for e in entries.values():
        if e.options:
            effect = f'<td colspan="2" style="{cell}">{html.escape(e.options)}</td>'
        else:
            effect = (f'<td style="{cell}">{html.escape(e.higher)}</td>'
                      f'<td style="{cell}">{html.escape(e.lower)}</td>')
        rows.append(f'<tr><td style="{cell};white-space:nowrap"><b>{html.escape(e.label)}'
                    f'</b></td><td style="{cell}">{html.escape(e.what)}</td>{effect}</tr>')
    table = ('<table style="border-collapse:collapse;font-size:12px;width:100%">'
             f'<tr>{head}</tr>{"".join(rows)}</table>')
    guide = widgets.Accordion(children=[widgets.HTML(table)])
    guide.set_title(0, title)
    guide.selected_index = None
    return guide


# ======================================================================
# Section headers and display helpers
# ======================================================================

def section(title, description=''):
    """Display a styled section header.

    Parameters
    ----------
    title : str
        Markdown-style header (e.g., '## 2. Segmentation').
    description : str
        Optional description text below the header.
    """
    html = f'<h3 style="color: #333; margin: 15px 0 5px 0;">{title}</h3>'
    if description:
        html += f'<p style="color: #666; font-size: 12px; margin: 0 0 10px 0;">{description}</p>'
    display(HTML(html))


def info(text):
    """Display an info/help text block."""
    display(HTML(
        f'<p style="color: #888; font-size: 11px; margin: 2px 0 8px 20px;">{text}</p>'))


def separator():
    """Display a horizontal rule."""
    display(HTML('<hr style="border: 1px solid #eee; margin: 15px 0;">'))


def status_bar(current_step, steps):
    """Display a pipeline progress bar.

    Parameters
    ----------
    current_step : str
        Current step label (e.g., 'E').
    steps : list of str
        All step labels (e.g., ['A', 'B', 'C', 'D', 'E', 'F', 'G']).
    """
    display(HTML(status_bar_html(current_step, steps)))


def _text_on(color):
    """Black or white text, whichever reads better on *color* (``#rrggbb``)."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return '#000' if 0.299 * r + 0.587 * g + 0.114 * b > 150 else '#fff'


def status_bar_html(current_step, steps):
    """The pipeline bar of :func:`status_bar` as HTML: the current step in
    its colour (:data:`STEP_COLORS`), earlier steps green, later ones grey."""
    parts = []
    current_idx = steps.index(current_step) if current_step in steps else -1
    for idx, s in enumerate(steps):
        name = STEP_NAMES.get(s, s)
        optional = s in OPTIONAL_STEPS
        if s == current_step:
            bg = STEP_COLORS.get(s, '#3498db')
            parts.append(
                f'<span style="background: {bg}; color: {_text_on(bg)}; '
                f'padding: 3px 10px; border-radius: 12px; '
                f'font-weight: bold; font-size: 11px;" '
                f'title="{name}">{s}</span>')
        elif idx < current_idx:
            parts.append(
                f'<span style="color: #27ae60; padding: 3px 8px; '
                f'font-size: 11px;" title="{name}">{s}</span>')
        else:
            style = 'font-style: italic; ' if optional else ''
            parts.append(
                f'<span style="color: #bbb; {style}padding: 3px 8px; '
                f'font-size: 11px;" title="{name}">{s}</span>')
    arrows = ' <span style="color: #ccc;">&#8594;</span> '.join(parts)
    return (f'<div style="background: #f8f8f8; padding: 8px 15px; '
            f'border-radius: 8px; margin: 5px 0 15px 0; '
            f'border: 1px solid #e0e0e0;">'
            f'<b style="color: #555; font-size: 11px;">MORPHISTO Pipeline:</b> '
            f'{arrows}</div>')


# ======================================================================
# Output widget helper
# ======================================================================

def output_area():
    """Create a standard output widget for capturing cell output."""
    return widgets.Output()


def format_duration(seconds: float) -> str:
    """``42 s``, ``12 min``, ``1 h 05 min``."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f'{seconds:.0f} s'
    minutes = int(round(seconds / 60))
    if minutes < 60:
        return f'{minutes} min'
    return f'{minutes // 60} h {minutes % 60:02d} min'


class ProgressBar:
    """Progress bar for long loops reporting ``(done, total)``: the bar, the
    counts, the time elapsed and an estimate of the time left.  Pass
    :meth:`update` as the progress callback and display :attr:`widget`."""

    def __init__(self, description: str = '', width: str = '420px') -> None:
        self.bar = widgets.FloatProgress(value=0.0, min=0.0, max=1.0, bar_style='info',
                                         description=description,
                                         style={'description_width': 'initial'},
                                         layout=_layout(width))
        self.label = widgets.HTML()
        self.widget = widgets.HBox([self.bar, self.label])
        self._t0 = time.time()

    def update(self, done: int, total: int) -> None:
        frac = done / total if total else 1.0
        elapsed = time.time() - self._t0
        text = f'{100 * frac:.0f}%  ({done}/{total}),  {format_duration(elapsed)} elapsed'
        if 0 < done < total:
            text += f',  ~{format_duration(elapsed / done * (total - done))} left'
        self.bar.value = min(max(frac, 0.0), 1.0)
        self.label.value = f'<span style="font-family:monospace">{text}</span>'
        if done >= total:
            self.bar.bar_style = 'success'

    def fail(self) -> None:
        self.bar.bar_style = 'danger'


# ======================================================================
# Standard notebook setup
# ======================================================================

PIPELINE_STEPS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']

STEP_NAMES = {
    'A': 'Alignment',
    'B': 'Spectral Unmixing',
    'C': 'Deconvolution',
    'D': 'Image Restoration',
    'E': 'Nuclear Segmentation',
    'F': 'Nuclear Classification',
    'G': 'Cell Segmentation',
    'H': 'Morphology Analysis',
    'I': 'Cytometry Analysis',
    'J': 'Comparative Analysis',
}

# Steps that can be skipped (user goes directly to the next)
OPTIONAL_STEPS = {'A', 'B'}

# Each step's colour: its notebook's title banner, part headings and step
# badges, and its pill in the pipeline bar
STEP_COLORS = {
    'A': '#6fa8dc',
    'B': '#b39ddb',
    'C': '#5fc4b4',
    'D': '#8cc56f',
    'E': '#eaa75e',
    'F': '#ec5535',
    'G': '#c7528c',
    'H': '#7a9033',
    'I': '#90e0ef',
    'J': '#c9a27e',
}


def notebook_header(step, title=None, notebook=None):
    """Display the pipeline bar (A ... J, *step* highlighted) with the
    notebook lock on its right.

    The notebook's title is the banner in its first markdown cell; *title*
    adds an ``<h1>`` above the bar only when given (notebooks without a
    banner).  *notebook* names the ``.ipynb`` the lock protects when the
    frontend does not say (default: the step's notebook).
    """
    if title:
        display(HTML(f'<h1 style="color: #222; margin-bottom: 0;">{title}</h1>'))
    bar = widgets.HTML(status_bar_html(step, PIPELINE_STEPS))
    try:
        import morphisto_io
        import morphisto_init
        lock = morphisto_io.lock_button(notebook or morphisto_init._NOTEBOOK_NAMES.get(step))
    except Exception:
        lock = None
    if lock is None:
        display(bar)
        return
    lock.layout.margin = '9px 0 0 12px'
    display(widgets.HBox([bar, lock], layout=widgets.Layout(align_items='flex-start')))


# Singleton-style access: import morphisto_widgets as mw; mw.file_row(...)
# All functions are module-level, so they work directly.
