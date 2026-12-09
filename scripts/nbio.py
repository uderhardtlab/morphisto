"""
scripts/nbio.py
Edit pipeline notebooks (.ipynb) without disturbing the rest of the file,
and build their headings in the house style.

The file is rewritten exactly as PyCharm / Jupyter wrote it -- indent 1,
non-ASCII kept, ``\\uXXXX`` escapes in upper-case hex, its own line ends and
final newline -- so only the cells you change differ.  :func:`load` checks
that round trip before anything is edited and refuses a file it cannot
reproduce byte for byte.

Usage::

    import nbio
    nb = nbio.load(path)            # nb.cells: list of cell dicts
    nb.cells[3] = nbio.md(nbio.part('1. LOAD DATA', 'H'))
    nb.cells.insert(5, nbio.code('repair.display()'))
    nb.save()

House style (the colour of each step: ``morphisto_widgets.STEP_COLORS``):

- :func:`banner` -- title banner, first cell (``#`` heading);
- :func:`part`   -- a part of the notebook (``##``, bar left and below);
- :func:`step`   -- a numbered step or ``OPTION`` inside a part (``###``).

Headings stay markdown ``#`` lines with the style on an inner span: PyCharm
folds sections only under markdown headings.
"""

from __future__ import annotations

import json
import re
import sys
import uuid
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_ESC = re.compile(r'(?<!\\)((?:\\\\)*)\\u([0-9a-f]{4})')


def _upper_escapes(text: str) -> str:
    return _ESC.sub(lambda m: m.group(1) + '\\u' + m.group(2).upper(), text)


def _dumps(nb: dict, newline: str, final_newline: bool, upper: bool) -> str:
    text = json.dumps(nb, indent=1, ensure_ascii=False)
    if upper:
        text = _upper_escapes(text)
    if final_newline:
        text += '\n'
    return text.replace('\n', newline) if newline != '\n' else text


class Notebook:
    """A loaded notebook: :attr:`cells` to edit, :meth:`save` to write."""

    def __init__(self, path: Path, data: dict, newline: str, final_newline: bool,
                 upper: bool) -> None:
        self.path, self.data = path, data
        self.newline, self.final_newline, self.upper = newline, final_newline, upper

    @property
    def cells(self) -> list:
        return self.data['cells']

    def source(self, i: int) -> str:
        src = self.cells[i]['source']
        return ''.join(src) if isinstance(src, list) else src

    def set_source(self, i: int, text: str, clear_outputs: bool = True) -> None:
        """Replace cell *i*'s text (kept as the cell's own str / list type);
        a code cell's stale outputs go."""
        cell = self.cells[i]
        cell['source'] = _as_lines(text) if isinstance(cell['source'], list) else text
        if cell['cell_type'] == 'code' and clear_outputs:
            cell['outputs'] = []
            cell['execution_count'] = None

    def find(self, pattern: str, start: int = 0) -> int:
        """Index of the first cell from *start* whose text matches *pattern*."""
        rx = re.compile(pattern)
        for i in range(start, len(self.cells)):
            if rx.search(self.source(i)):
                return i
        raise KeyError(f'no cell matches {pattern!r} in {self.path.name}')

    def text(self) -> str:
        return _dumps(self.data, self.newline, self.final_newline, self.upper)

    def save(self, path=None) -> Path:
        path = Path(path or self.path)
        path.write_bytes(self.text().encode('utf-8'))
        return path


def load(path) -> Notebook:
    """Read *path*, learning its format; raises when the round trip would
    change bytes nobody edited."""
    path = Path(path)
    raw = path.read_bytes().decode('utf-8')
    newline = '\r\n' if '\r\n' in raw else '\n'
    final_newline = raw.endswith(newline)
    data = json.loads(raw)
    upper = bool(re.search(r'\\u[0-9A-F]{4}', raw)) or not re.search(r'\\u[0-9a-f]{4}', raw)
    nb = Notebook(path, data, newline, final_newline, upper)
    if nb.text() != raw:
        nb.upper = not upper
        if nb.text() != raw:
            raise ValueError(f'{path.name}: cannot rewrite it byte for byte -- edit by hand')
    return nb


def _as_lines(text: str) -> list:
    lines = text.split('\n')
    return [ln + '\n' for ln in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def _id() -> str:
    return uuid.uuid4().hex[:16]


def md(text: str) -> dict:
    return {'cell_type': 'markdown', 'id': _id(), 'metadata': {}, 'source': _as_lines(text)}


def code(text: str) -> dict:
    return {'cell_type': 'code', 'execution_count': None, 'id': _id(), 'metadata': {},
            'outputs': [], 'source': _as_lines(text)}


# ----------------------------------------------------------------------------
# House style
# ----------------------------------------------------------------------------

def colors(step: str):
    """(colour, text colour) of pipeline step *step*."""
    import morphisto_widgets as mw
    c = mw.STEP_COLORS[step]
    return c, mw._text_on(c)


def banner(title: str, step: str) -> str:
    c, t = colors(step)
    return (f'# <span style="display:block;background:{c};color:{t};border-radius:8px;'
            f'padding:10px 16px">{title}</span>')


def part(title: str, step: str) -> str:
    c, _ = colors(step)
    return (f'## <span style="display:block;border-left:6px solid {c};border-bottom:4px solid '
            f'{c};padding-left:10px;padding-bottom:4px">{title}</span>')


def step(badge, title: str, step_letter: str, color: str = None) -> str:
    c, t = colors(step_letter)
    if color:
        import morphisto_widgets as mw
        c, t = color, mw._text_on(color)
    return (f'### <span style="background:{c};color:{t};border-radius:4px;padding:0 8px;'
            f'margin-right:8px">{badge}</span>{title}')


FREE_MEMORY_COLOR = '#d62828'


def finish_cells(step_letter: str) -> list:
    """The FINISH part every notebook ends with: a cell that ends the kernel
    (frees its memory). The run record needs no cell: it writes
    ``report.html`` by itself after every step."""
    return [
        md(part('FINISH', step_letter)),
        md(step('FREE MEMORY', 'End the kernel', step_letter, FREE_MEMORY_COLOR) + '\n\n'
           'Ends this kernel and frees its memory before the next notebook. Export first: '
           'everything not written is lost.'),
        code('# End the kernel (frees its memory)\n'
             'import os\n'
             'os._exit(0)'),
    ]


if __name__ == '__main__':          # check every notebook round-trips
    root = Path(__file__).resolve().parents[1] / 'notebooks'
    for p in sorted(q for q in root.rglob('*.ipynb') if '.ipynb_checkpoints' not in q.parts):
        try:
            load(p)
            print('ok  ', p.name)
        except Exception as exc:
            print('FAIL', p.name, exc)
