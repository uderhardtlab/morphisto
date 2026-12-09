"""
Consistent styling for all visualizations.
Supports light and dark themes via ``set_theme()``.
"""

import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib import rcParams

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:          # e.g. the deepcadrt environment
    HAS_SEABORN = False
import numpy as np

# --- Theme definitions ---
_THEMES = {
    'dark': {
        'background': '#1a2332',
        'grid': '#2d3748',
        'text': '#e6edf3',
        'spine': '#2d3748',
        'legend_bg': '#1a2332',
        'legend_edge': '#2d3748',
    },
    'light': {
        'background': '#ffffff',
        'grid': '#e0e0e0',
        'text': '#222222',
        'spine': '#cccccc',
        'legend_bg': '#ffffff',
        'legend_edge': '#cccccc',
    },
}

# Module-level globals (read dynamically by Colors class and all plot functions)
DARK_BACKGROUND = '#1a2332'
GRID_COLOR = '#2d3748'
TEXT_COLOR = '#e6edf3'
ACCENT_BLUE = '#58a6ff'
ACCENT_ORANGE = '#ff7b72'
ACCENT_GREEN = '#3fb950'
ACCENT_PURPLE = '#bc8cff'
ACCENT_YELLOW = '#d29922'

# Categorical palette -- works on both light and dark backgrounds
CATEGORICAL_COLORS = [
    '#58a6ff',  # Blue
    '#3fb950',  # Green
    '#ff7b72',  # Coral
    '#bc8cff',  # Purple
    '#d29922',  # Gold
    '#f778ba',  # Pink
    '#56d4dd',  # Cyan
    '#ffa657',  # Orange
    '#7ee787',  # Light green
    '#a5d6ff',  # Light blue
]

SEQUENTIAL_CMAP = 'viridis'
DIVERGING_CMAP = 'RdYlBu_r'

# Track current theme
_current_theme = 'dark'


def set_theme(theme: str = 'dark', verbose: bool = True):
    """Set the global plotting theme.

    Parameters
    ----------
    theme : str
        ``'dark'`` or ``'light'``.
    """
    global DARK_BACKGROUND, GRID_COLOR, TEXT_COLOR, _current_theme

    if theme not in _THEMES:
        raise ValueError(f"Unknown theme '{theme}'. Use 'dark' or 'light'.")

    t = _THEMES[theme]
    DARK_BACKGROUND = t['background']
    GRID_COLOR = t['grid']
    TEXT_COLOR = t['text']
    _current_theme = theme

    # Apply to matplotlib
    _apply_rcparams()

    if verbose:
        label = 'Light' if theme == 'light' else 'Dark'
        print(f"{label} theme applied (bg={DARK_BACKGROUND}, text={TEXT_COLOR})")


def _apply_rcparams():
    """Push current globals into matplotlib rcParams."""
    plt.rcdefaults()
    if HAS_SEABORN:
        sns.set_palette(CATEGORICAL_COLORS)
    else:
        rcParams['axes.prop_cycle'] = cycler(color=CATEGORICAL_COLORS)

    t = _THEMES.get(_current_theme, _THEMES['dark'])

    rcParams.update({
        'figure.facecolor': DARK_BACKGROUND,
        'figure.edgecolor': DARK_BACKGROUND,
        'figure.dpi': 150,

        'axes.facecolor': DARK_BACKGROUND,
        'axes.edgecolor': t['spine'],
        'axes.labelcolor': TEXT_COLOR,
        'axes.titlecolor': TEXT_COLOR,
        'axes.grid': True,
        'axes.axisbelow': True,
        'axes.linewidth': 1.0,

        'grid.color': GRID_COLOR,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.8,
        'grid.linestyle': '--',

        'xtick.color': TEXT_COLOR,
        'ytick.color': TEXT_COLOR,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,

        'text.color': TEXT_COLOR,
        'font.size': 11,
        'mathtext.fontset': 'dejavusans',

        'legend.facecolor': t['legend_bg'],
        'legend.edgecolor': t['legend_edge'],
        'legend.framealpha': 0.9,

        'savefig.facecolor': DARK_BACKGROUND,
        'savefig.edgecolor': DARK_BACKGROUND,
        'savefig.dpi': 150,
    })


def setup_plot_style():
    """Configure matplotlib with the current theme. Call once per notebook."""
    _apply_rcparams()
    t_name = 'Light' if _current_theme == 'light' else 'Dark'
    print(f"{t_name} theme styling applied")
    print(f"  Background: {DARK_BACKGROUND}")
    print(f"  Text: {TEXT_COLOR}")
    print(f"  Grid: {GRID_COLOR}")


def get_theme() -> str:
    """Return the current theme name ('dark' or 'light')."""
    return _current_theme


def get_subplots(nrows=1, ncols=1, figsize=(12, 6), **kwargs):
    """Create figure and axes with consistent theme styling.

    Parameters
    ----------
    nrows, ncols : int
        Subplot grid dimensions.
    figsize : tuple
        Figure size.

    Returns
    -------
    fig, axes
    """
    bg = globals()['DARK_BACKGROUND']
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize,
                             facecolor=bg, **kwargs)
    if isinstance(axes, np.ndarray):
        for ax in axes.flat:
            ax.set_facecolor(bg)
    else:
        axes.set_facecolor(bg)
    return fig, axes


def style_axis(ax, title='', xlabel='', ylabel=''):
    """Apply theme styling to a single axis. Alias for ``style_axes``."""
    style_axes(ax, title=title, xlabel=xlabel, ylabel=ylabel)


def finalize_plot(fig, tight_layout=True):
    """Apply final styling and layout to a figure."""
    bg = globals()['DARK_BACKGROUND']
    fig.patch.set_facecolor(bg)
    if tight_layout:
        try:
            fig.tight_layout()
        except Exception:
            pass


def get_figure(figsize=(12, 6), **kwargs):
    """Create a figure with consistent theme styling."""
    current_background = globals()['DARK_BACKGROUND']
    fig = plt.figure(figsize=figsize, facecolor=current_background, **kwargs)
    return fig


def get_axes(fig=None, figsize=(12, 6), subplot_spec=None, **kwargs):
    """Create axes with consistent theme styling."""
    if fig is None:
        fig = get_figure(figsize=figsize)

    current_background = globals()['DARK_BACKGROUND']

    if subplot_spec is not None:
        ax = fig.add_subplot(subplot_spec, **kwargs)
    else:
        ax = fig.add_subplot(111, **kwargs)

    ax.set_facecolor(current_background)
    return fig, ax


def style_axes(ax, title='', xlabel='', ylabel=''):
    """Apply consistent styling to axes."""
    current_background = globals()['DARK_BACKGROUND']
    current_text = globals()['TEXT_COLOR']
    current_grid = globals()['GRID_COLOR']

    ax.set_facecolor(current_background)
    ax.set_title(title, color=current_text, fontsize=12, fontweight='bold')
    ax.set_xlabel(xlabel, color=current_text, fontsize=10)
    ax.set_ylabel(ylabel, color=current_text, fontsize=10)
    ax.tick_params(colors=current_text, labelsize=9)
    ax.grid(True, color=current_grid, alpha=0.3, linewidth=0.8, linestyle='--')
    for spine in ax.spines.values():
        spine.set_color(current_grid)


def save_figure(fig, filepath, dpi=150, **kwargs):
    """Save figure with current theme background."""
    fig.savefig(
        filepath,
        dpi=dpi,
        facecolor=DARK_BACKGROUND,
        edgecolor=DARK_BACKGROUND,
        bbox_inches='tight',
        **kwargs
    )
    print(f"Figure saved: {filepath}")


# Convenient color access
class Colors:
    """Easy access to theme colors -- reads from module globals dynamically."""

    @property
    def background(self):
        return globals()['DARK_BACKGROUND']

    @property
    def grid(self):
        return globals()['GRID_COLOR']

    @property
    def text(self):
        return globals()['TEXT_COLOR']

    @property
    def blue(self):
        return globals()['ACCENT_BLUE']

    @property
    def orange(self):
        return globals()['ACCENT_ORANGE']

    @property
    def green(self):
        return globals()['ACCENT_GREEN']

    @property
    def purple(self):
        return globals()['ACCENT_PURPLE']

    @property
    def yellow(self):
        return globals()['ACCENT_YELLOW']

    @property
    def categorical(self):
        return globals()['CATEGORICAL_COLORS']

    @staticmethod
    def get_cmap(name='viridis'):
        return plt.get_cmap(name)


# Create a singleton instance
Colors = Colors()
