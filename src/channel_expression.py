"""Channel expressions: derive volumes from the channels of one file.

A channel field holds comma-separated entries and every entry yields one
volume: a channel index (``3``) or an arithmetic expression over channels
written ``c<N>`` (``ch<N>`` also works)::

    0, c0+c1+c7, 0.5*c2 - c4, max(c0, c1), mean(c0, c1, c7)

Supported are ``+ - * /``, unary minus, numeric constants, parentheses and
the element-wise functions ``max``, ``min`` and ``mean``.  An expression is
checked against this grammar with :mod:`ast` and evaluated by walking the
tree; nothing is passed to ``eval``.

Expressions are evaluated in float32, so sums of uint16 channels cannot
overflow; division by zero gives 0.  With ``binary=True`` every channel
enters as 0/1 and the result is thresholded at > 0, which turns the
arithmetic into set operations: ``c0+c1`` union, ``c0*c1`` overlap,
``c0-c1`` c0 without c1.
"""

from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from functools import reduce
from typing import Callable, Dict, List, Tuple, Union

import numpy as np

_CHANNEL = re.compile(r"ch?(\d+)")


def _safe_divide(a, b):
    """``a / b`` with 0 where ``b == 0``."""
    if np.ndim(b) == 0:
        return a / b if b else a * 0.0
    out = np.zeros(np.broadcast_shapes(np.shape(a), np.shape(b)), np.float32)
    np.divide(a, b, out=out, where=b != 0)
    return out


_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: _safe_divide,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCTIONS = {
    "max": lambda args: reduce(np.maximum, args),
    "min": lambda args: reduce(np.minimum, args),
    "mean": lambda args: sum(args) / len(args),
}


@dataclass(frozen=True)
class ChannelSpec:
    """One entry of a channel field.

    Attributes
    ----------
    text : str
        The entry without whitespace: a channel index or an expression.
    channels : tuple of int
        Channels the entry reads, ascending.
    """

    text: str
    channels: Tuple[int, ...]

    @property
    def is_single(self) -> bool:
        """True for a plain channel (``3`` or ``c3``), read unchanged."""
        return self.text.isdigit() or _CHANNEL.fullmatch(self.text) is not None

    @property
    def label(self) -> str:
        """``c3`` for a plain channel, the expression text otherwise."""
        return f"c{self.channels[0]}" if self.is_single else self.text


def _channels_of(node: ast.AST, entry: str) -> set:
    """Channels referenced by *node*; ValueError outside the grammar."""
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        return _channels_of(node.left, entry) | _channels_of(node.right, entry)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _channels_of(node.operand, entry)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS and node.args and not node.keywords):
        return set().union(*(_channels_of(arg, entry) for arg in node.args))
    if isinstance(node, ast.Name) and _CHANNEL.fullmatch(node.id):
        return {int(_CHANNEL.fullmatch(node.id).group(1))}
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return set()
    raise ValueError(
        f"'{entry}': unsupported element '{ast.unparse(node)}' -- use channels "
        "c<N>, numbers, + - * /, max(), min(), mean()")


def _split_entries(text: str) -> List[str]:
    """Split at commas and semicolons outside parentheses."""
    entries, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char in ",;" and depth == 0:
            entries.append(text[start:i])
            start = i + 1
    entries.append(text[start:])
    return [e.strip() for e in entries if e.strip()]


def _parse_entry(entry: str) -> ChannelSpec:
    text = "".join(entry.split())
    if text.isdigit():
        return ChannelSpec(str(int(text)), (int(text),))
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Cannot read channel expression '{entry}': {exc.msg}") from None
    channels = _channels_of(tree.body, entry)
    if not channels:
        raise ValueError(
            f"'{entry}' reads no channel -- write channels as c0, c1, ... "
            "(e.g. c0+c1+c7)")
    return ChannelSpec(text, tuple(sorted(channels)))


def parse_channel_specs(text: Union[str, int]) -> List[ChannelSpec]:
    """Parse a channel field into one :class:`ChannelSpec` per entry.

    Parameters
    ----------
    text : str or int
        Comma- (or semicolon-) separated channel indices and expressions;
        blank means channel 0.

    Returns
    -------
    list of ChannelSpec
        In input order, duplicates (same label) dropped.

    Raises
    ------
    ValueError
        For an entry outside the grammar or one that reads no channel.
    """
    if isinstance(text, (int, np.integer)):
        text = str(text)
    specs = [_parse_entry(e) for e in _split_entries(str(text))]
    if not specs:
        return [ChannelSpec("0", (0,))]
    return list({s.label: s for s in specs}.values())


def _evaluate(node: ast.AST, channel: Callable[[int], np.ndarray]):
    if isinstance(node, ast.BinOp):
        return _BINARY_OPS[type(node.op)](
            _evaluate(node.left, channel), _evaluate(node.right, channel))
    if isinstance(node, ast.UnaryOp):
        return _UNARY_OPS[type(node.op)](_evaluate(node.operand, channel))
    if isinstance(node, ast.Call):
        return _FUNCTIONS[node.func.id]([_evaluate(a, channel) for a in node.args])
    if isinstance(node, ast.Name):
        return channel(int(_CHANNEL.fullmatch(node.id).group(1)))
    return node.value


def evaluate_spec(spec: ChannelSpec, load: Callable[[int], np.ndarray],
                  binary: bool = False) -> np.ndarray:
    """Volume for one entry.

    Parameters
    ----------
    spec : ChannelSpec
        Entry from :func:`parse_channel_specs`.
    load : callable
        ``load(channel) -> ndarray`` for one channel of the file.
    binary : bool
        Treat channels as masks: 0/1 inputs, boolean result (> 0).

    Returns
    -------
    np.ndarray
        A plain channel unchanged (``> 0`` if *binary*); an expression as
        float32 (bool if *binary*).
    """
    if spec.is_single:
        vol = load(spec.channels[0])
        return vol > 0 if binary else vol

    def channel(c: int) -> np.ndarray:
        vol = load(c)
        return (vol > 0).astype(np.float32) if binary else vol.astype(np.float32)

    result = np.asarray(_evaluate(ast.parse(spec.text, mode="eval").body, channel),
                        dtype=np.float32)
    return result > 0 if binary else result


def load_specs(specs: List[ChannelSpec], load: Callable[[int], np.ndarray],
               binary: bool = False) -> Dict[str, np.ndarray]:
    """Evaluate every entry, reading each channel once.

    Parameters
    ----------
    specs : list of ChannelSpec
        Entries from :func:`parse_channel_specs`.
    load : callable
        ``load(channel) -> ndarray`` for one channel of the file.
    binary : bool
        See :func:`evaluate_spec`.

    Returns
    -------
    dict
        ``{spec.label: volume}`` in entry order.
    """
    cache: Dict[int, np.ndarray] = {}

    def cached(c: int) -> np.ndarray:
        if c not in cache:
            cache[c] = load(c)
        return cache[c]

    return {spec.label: evaluate_spec(spec, cached, binary) for spec in specs}
