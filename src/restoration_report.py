"""
src/restoration_report.py
Self-contained HTML report of an image-restoration run
(``notebooks/X_image_restoration.ipynb``).

One file, images embedded as PNG: the input, the geometry, every channel's
recipe with its parameters and fitted values, thumbnails / histograms /
metrics after every step (from the preview), plots of fitted curves and
profiles, the full-resolution check boxes, the run (output, time, memory
plan, compute device) and the recipe as JSON for re-use.
"""

from __future__ import annotations

import base64
import html
import io
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use('Agg', force=False)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import restoration_backend as rb  # noqa: E402
import restoration_ops as ro  # noqa: E402
import restoration_pipeline as rp  # noqa: E402

CSS = """
body { font-family: -apple-system, Segoe UI, Helvetica, Arial, sans-serif; margin: 24px auto;
       max-width: 1200px; color: #222; background: #fff; padding: 0 16px; }
h1 { font-size: 22px; margin-bottom: 4px; } h2 { font-size: 18px; margin-top: 32px;
     border-bottom: 1px solid #ddd; padding-bottom: 4px; } h3 { font-size: 15px; }
table { border-collapse: collapse; margin: 8px 0 16px; font-size: 13px; }
td, th { border: 1px solid #ddd; padding: 3px 8px; text-align: left; vertical-align: top; }
th { background: #f4f4f4; } .muted { color: #777; font-size: 12px; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
img { max-width: 100%; } pre { background: #f7f7f7; padding: 8px; font-size: 12px;
      overflow-x: auto; } .tag { display: inline-block; padding: 1px 6px; border-radius: 3px;
      font-size: 11px; background: #eef; margin-right: 4px; } .copied { background: #eee; }
"""


def _png(fig, dpi: int = 90) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    # block + zero margins: some notebook frontends centre inline images
    return ('<img style="display:block; margin:4px 0; max-width:100%" '
            'src="data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode() + '">')


DISPLAY = {'cmap': 'inferno', 'gamma': 1.0}     # colour map / display gamma of panels
COLORMAPS = ('inferno', 'magma', 'viridis', 'turbo', 'gray')


def set_display(cmap: str = None, gamma: float = None) -> None:
    """Colour map and display gamma for every intensity panel drawn here
    (display only: the data are not changed)."""
    if cmap is not None:
        DISPLAY['cmap'] = cmap
    if gamma is not None:
        DISPLAY['gamma'] = float(gamma)


def _show(ax, img: np.ndarray, title: str = '', aspect: float = 1.0,
          limits=None) -> None:
    """Intensity panel in the display colour map and gamma: on *limits*
    (e.g. one range shared by all steps so brightness changes stay
    visible), else auto-contrasted to its own 0.5-99.8 percentiles."""
    from matplotlib.colors import PowerNorm

    if limits is None:
        limits = np.percentile(img, [0.5, 99.8]) if img.size else (0, 1)
    lo, hi = float(limits[0]), float(limits[1])
    norm = PowerNorm(DISPLAY['gamma'], vmin=lo, vmax=max(hi, lo + 1e-6), clip=True)
    ax.imshow(img, cmap=DISPLAY['cmap'], norm=norm, interpolation='nearest', aspect=aspect)
    ax.set_title(title, fontsize=8)
    ax.axis('off')


def _esc(v) -> str:
    return html.escape(str(v))


def _fmt(v) -> str:
    if isinstance(v, float):
        return f'{v:.4g}'
    return _esc(v)


# ----------------------------------------------------------------------------
# Sections
# ----------------------------------------------------------------------------

def _input_table(fitted: rp.Fitted) -> str:
    s = fitted.source
    d = s.levels[fitted.level]
    rows = [('File', s.path), ('Channels', ', '.join(f'{c}: {n}' for c, n in
                                                     enumerate(s.channel_names))),
            ('Shape (Z, Y, X)', ' x '.join(map(str, s.shape0))), ('Data type', s.dtype),
            ('Voxel (um)', ' x '.join(f'{v:.4g}' for v in s.voxel0)),
            ('Pyramid', ', '.join(f"L{x['level']} {'x'.join(map(str, x['shape']))}"
                                  for x in s.levels)),
            ('Preview', f"level {fitted.level}, {'x'.join(map(str, d['shape']))}, voxel "
                        + ' x '.join(f'{v:.3g}' for v in d['voxel_um']) + ' um')]
    return '<table>' + ''.join(f'<tr><th>{_esc(k)}</th><td>{_esc(v)}</td></tr>'
                               for k, v in rows) + '</table>'


def _steps_table(fitted: rp.Fitted, c: int) -> str:
    chain = fitted.recipe.chain(c)
    states = fitted.states.get(c, [])
    rows, k = [], 0
    for i, st in enumerate(chain):
        spec = ro.OPS[st.op]
        p = st.full_params()
        params = '<br>'.join(f'{_esc(par.label)}: <b>{_fmt(p[par.name])}</b>'
                             + (f' {par.unit}' if par.unit else '') for par in spec.params)
        if st.enabled:
            state = ro.public_state(states[k]) if k < len(states) else {}
            k += 1
            shown = {key: v for key, v in state.items()
                     if not isinstance(v, list) or len(v) <= 6}
            fit = '<br>'.join(f'{_esc(key)}: {_fmt(v)}' for key, v in shown.items()) or '-'
        else:
            fit = '<i>disabled</i>'
        rows.append(f'<tr><td>{i + 1}</td><td><b>{_esc(spec.label)}</b><br>'
                    f'<span class="muted">{_esc(spec.category)}</span></td>'
                    f'<td>{params}</td><td>{fit}</td></tr>')
    return ('<table><tr><th>#</th><th>Operation</th><th>Parameters</th>'
            '<th>Fitted on the preview</th></tr>' + ''.join(rows) + '</table>')


def _show_change(ax, cur: np.ndarray, prev: np.ndarray) -> None:
    """Signed pixel change of one step on the middle plane: red where the
    step raised the value, blue where it lowered it, white where nothing
    changed (scale symmetric around 0, at the 99.5th percentile of |change|)."""
    if cur.shape != prev.shape:
        ax.axis('off')
        return
    d = cur.astype(np.float32) - prev.astype(np.float32)
    lim = float(np.percentile(np.abs(d), 99.5)) or 1e-6
    ax.imshow(d, cmap='RdBu_r', vmin=-lim, vmax=lim, interpolation='nearest')
    ax.set_title(f'change: mean |d| {np.abs(d).mean():.3g}   (red +, blue -, +-{lim:.3g})',
                 fontsize=9)
    ax.axis('off')


DISPLAY_PCT = (0.5, 99.8)


def display_limits(images: Sequence[np.ndarray], pct=DISPLAY_PCT):
    """One display range for several images: from the lowest low percentile
    to the highest high percentile of any of them -- robust to single hot
    voxels, and nothing saturates in any image."""
    lows, highs = [], []
    for img in images:
        if img is None or not img.size:
            continue
        step = max(1, int(np.ceil((img.size / 5e6) ** (1 / img.ndim))))
        sample = img[tuple(slice(None, None, step) for _ in range(img.ndim))]
        lo, hi = np.percentile(sample, pct)
        lows.append(float(lo))
        highs.append(float(hi))
    if not lows:
        return (0.0, 1.0)
    lo, hi = min(lows), max(highs)
    return lo, (hi if hi > lo else lo + 1.0)


SCALE_MODES = ('all', 'input', 'auto')
SCALE_TEXT = {'all': 'every step on the same scale: 0.5-99.8 percentile range across all steps',
              'input': "every step on the input's 0.5-99.8 percentile range (brighter steps "
                       'may saturate)',
              'auto': 'each image stretched to its own 0.5-99.8 percentiles (shapes only, not '
                      'brightness)'}


def _gallery(summaries: List[Dict], labels: List[str], scale: str = 'all') -> str:
    """One row per step -- MIP XY, middle plane, change made by the step,
    MIP XZ -- so panels keep their size however long the recipe is.

    *scale*: ``'all'`` (default) draws every step on one range spanning all
    of them, ``'input'`` on the input's range, ``'auto'`` stretches each
    panel; with a shared scale brightness changes stay visible.
    """
    n = len(summaries)
    keys = ('mip_xy', 'mid_xy', 'mip_xz')
    if scale == 'all':
        lim = {k: display_limits([s[k] for s in summaries]) for k in keys}
    elif scale == 'input':
        lim = {k: display_limits([summaries[0][k]]) for k in keys}
    else:
        lim = {}
    fig, axes = plt.subplots(n, 4, figsize=(14, 3.6 * n), squeeze=False,
                             gridspec_kw={'width_ratios': [1, 1, 1, 0.7]})
    for j, (s, lab) in enumerate(zip(summaries, labels)):
        row = axes[j]
        _show(row[0], s['mip_xy'], 'MIP XY', limits=lim.get('mip_xy'))
        row[0].text(-0.06, 0.5, lab, rotation=90, ha='right', va='center', fontsize=10,
                    fontweight='bold', transform=row[0].transAxes)
        _show(row[1], s['mid_xy'], 'middle plane', limits=lim.get('mid_xy'))
        if j == 0:
            row[2].axis('off')
            row[2].text(0.5, 0.5, 'change made by each step\n(middle plane, step minus\n'
                        'the previous one)', ha='center', va='center', fontsize=9,
                        color='#555', transform=row[2].transAxes)
        else:
            _show_change(row[2], s['mid_xy'], summaries[j - 1]['mid_xy'])
        _show(row[3], s['mip_xz'], 'MIP XZ (true proportions)', s.get('aspect_xz', 1.0),
              limits=lim.get('mip_xz'))
    fig.tight_layout()
    return _png(fig, dpi=100)


def _histograms(summaries: List[Dict], labels: List[str]) -> str:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    cmap = plt.get_cmap('viridis', max(2, len(summaries)))
    for j, (s, lab) in enumerate(zip(summaries, labels)):
        counts, edges = s['hist']
        centres = (edges[:-1] + edges[1:]) / 2
        ax.plot(centres, np.maximum(counts, 0.5), color=cmap(j), lw=1.2, label=lab)
    ax.set_yscale('log')
    ax.set_xlabel('intensity')
    ax.set_ylabel('voxels (sampled)')
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    return _png(fig)


def _metrics_table(summaries: List[Dict], labels: List[str]) -> str:
    keys = [('mean', 'mean'), ('background', 'background (p10)'), ('p50', 'median'),
            ('p99', 'p99'), ('p99.9', 'p99.9'), ('noise', 'noise sigma'), ('snr', 'SNR'),
            ('contrast', 'contrast'), ('saturated', 'saturated')]
    head = '<tr><th>step</th>' + ''.join(f'<th>{_esc(l)}</th>' for _, l in keys) + '</tr>'
    rows = []
    for s, lab in zip(summaries, labels):
        m = s['metrics']
        cells = ''.join(f'<td class="num">{m[k] * 100:.2f}%</td>' if k == 'saturated'
                        else f'<td class="num">{m[k]:.4g}</td>' for k, _ in keys)
        rows.append(f'<tr><td>{_esc(lab)}</td>{cells}</tr>')
    return ('<table>' + head + ''.join(rows) + '</table><p class="muted">From the preview '
            'level. Noise: wavelet estimate on the middle plane; SNR = (p99 - median) / noise; '
            'contrast = (p99 - p1) / (p99 + p1). Gallery: all steps on one display scale.</p>')


def _fitted_plots(fitted: rp.Fitted, c: int) -> str:
    out = []
    states = fitted.states.get(c, [])
    for st, state in zip(ro.active(fitted.recipe.chain(c)), states):
        if st.op == 'depth' and 'gain' in state:
            fig, ax = plt.subplots(figsize=(7, 2.6))
            ax.plot(state['z_um'], state['level'], label='signal level')
            ax2 = ax.twinx()
            ax2.plot(state['z_um'], state['gain'], color='C1', label='gain')
            ax.set_xlabel('depth Z (um)')
            ax.set_ylabel('signal level')
            ax2.set_ylabel('gain', color='C1')
            ax.set_title('Depth attenuation correction', fontsize=9)
            fig.tight_layout()
            out.append(_png(fig))
        if st.op == 'flatfield' and 'profile' in state:
            fig, ax = plt.subplots(figsize=(4, 3.4))
            im = ax.imshow(state['profile'], cmap='magma')
            fig.colorbar(im, ax=ax, fraction=0.046)
            ax.set_title('Flat-field profile (divided out)', fontsize=9)
            ax.axis('off')
            out.append(_png(fig))
    return ''.join(out)


def _checks(checks: Sequence[Dict], names: Sequence[str]) -> str:
    if not checks:
        return '<p class="muted">No full-resolution checks were run.</p>'
    n = len(checks)
    fig, axes = plt.subplots(n, 2, figsize=(6.4, 3.0 * n), squeeze=False)
    for i, b in enumerate(checks):
        z = b['raw'].shape[0] // 2
        ctr = ', '.join(f'{v:.0f}' for v in b['centre_um'])
        lim = display_limits([b['raw'][z], b['processed'][z]])
        _show(axes[i, 0], b['raw'][z], f"box {b['index']} ch{b['channel']} "
                                        f"{names[b['channel']]} at ({ctr}) um: raw", limits=lim)
        _show(axes[i, 1], b['processed'][z], 'processed', limits=lim)
    fig.tight_layout()
    return _png(fig) + ('<p class="muted">Full resolution, middle plane of each box; raw and '
                        'processed on one display scale.</p>')


def _orientation(fitted: rp.Fitted, c: int) -> str:
    g = fitted.recipe.geometry
    if g.is_identity() or c not in fitted.after:
        return ''
    mip = fitted.after[c].max(axis=0)
    out = rp.apply_geometry(mip[None], g)[0]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4))
    _show(axes[0], mip, 'acquisition orientation')
    _show(axes[1], out, 'output orientation')
    fig.tight_layout()
    return _png(fig)


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def build_report(fitted: rp.Fitted, path: str | Path, run: Optional[Dict] = None,
                 checks: Optional[Sequence[Dict]] = None, title: str = 'Image restoration'
                 ) -> Path:
    """Write the HTML report for a fitted recipe (and its run, if done)."""
    path = Path(path)
    s, recipe = fitted.source, fitted.recipe
    parts = [f'<h1>{_esc(title)}: {_esc(s.path.name)}</h1>',
             f'<p class="muted">{time.strftime("%Y-%m-%d %H:%M")} &middot; '
             f'compute: {_esc(rb.describe())}</p>']

    parts.append('<h2>Result</h2>')
    if run:
        mp = run.get('memory_plan')
        rows = [('Output', run['output']), ('Shape (Z, Y, X)', ' x '.join(map(str, run['shape_zyx']))),
                ('Data type', run['dtype']), ('Size', f"{run['size_bytes'] / 1e9:.2f} GB"),
                ('Run time', f"{run['seconds'] / 60:.1f} min"),
                ('Memory plan', rp.describe_memory_plan(mp) if mp else '-')]
        parts.append('<table>' + ''.join(f'<tr><th>{_esc(k)}</th><td>{_esc(v)}</td></tr>'
                                         for k, v in rows) + '</table>')
    else:
        parts.append('<p class="muted">Not written yet: this report covers the preview '
                     'and checks only.</p>')

    parts += ['<h2>Input</h2>', _input_table(fitted),
              '<h2>Geometry</h2>', f'<p>{_esc(recipe.geometry.describe())}; output data type: '
              f'{_esc(rp.output_dtype(recipe, s))}</p>']
    first = next((c for c in fitted.after if recipe.processed(c)), None)
    if first is not None:
        parts.append(_orientation(fitted, first))

    written = recipe.output_channels(s.n_channels)
    for c in range(s.n_channels):
        name = s.channel_names[c]
        # a computed channel (channel arithmetic): its formula in the heading
        heading = (f'{name} = {s.derived_of(c).describe(s.channel_names)}'
                   if s.is_derived(c) else name)
        if c not in written:
            parts.append(f'<h2>Channel {c}: {_esc(heading)} <span class="tag copied">not '
                         f'written</span></h2>')
            continue
        if not recipe.processed(c):
            parts.append(f'<h2>Channel {c}: {_esc(heading)} <span class="tag copied">copied '
                         f'unchanged</span></h2>')
            continue
        kept = (f' <span class="tag copied">+ original kept as "{_esc(name)}"; restored '
                f'written as "{_esc(name)} restored"</span>' if recipe.keeps_original(c) else '')
        parts.append(f'<h2>Channel {c}: {_esc(heading)} <span class="tag">'
                     f'{len(ro.active(recipe.chain(c)))} step(s)</span>{kept}</h2>')
        parts.append(_steps_table(fitted, c))
        for note in fitted.notes.get(c, []):
            parts.append(f'<p class="muted">NOTE {_esc(note)}</p>')
        sums = fitted.summaries.get(c) or []
        if sums:
            labels = ['input'] + [f'{i + 1}. {ro.OPS[st.op].label}'
                                  for i, st in enumerate(ro.active(recipe.chain(c)))]
            labels = labels[:len(sums)]
            parts += ['<h3>Step by step (preview)</h3>', _gallery(sums, labels),
                      '<h3>Histograms</h3>', _histograms(sums, labels),
                      '<h3>Metrics</h3>', _metrics_table(sums, labels)]
        plots = _fitted_plots(fitted, c)
        if plots:
            parts += ['<h3>Fitted corrections</h3>', plots]

    parts += ['<h2>Full-resolution checks</h2>', _checks(checks or [], s.channel_names),
              '<h2>Recipe</h2><details><summary>JSON (load it in the notebook to re-apply '
              'or batch)</summary><pre>' + _esc(json.dumps(recipe.to_dict(), indent=2))
              + '</pre></details>']
    doc = ('<!DOCTYPE html><html><head><meta charset="utf-8"><title>Restoration report'
           f'</title><style>{CSS}</style></head><body>' + '\n'.join(parts) + '</body></html>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding='utf-8')
    return path
