"""
src/training_overview.py
Every trained nuclei model on one HTML page::

    <runs_dir>/overview.html

One row per model -- base model, crops and slices, slice generation,
augmentation, training settings, test set and test F1 -- and a click on a row
opens its details: test metrics per source, checkpoint scores, training curve,
notes and the files of the run.  Built from the run records
(:mod:`training_record`); model files trained before records existed are
listed with what is known about them (normalization sidecar, notes).

Rewritten after every training run and by the TRAINING RUNS cell of
``notebooks/morphisto/E_nuclear_segmentation.ipynb``.
"""

from __future__ import annotations

import html
import json
import string
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

from training_record import (CURVE_FILE, LOG_FILE, METRICS_FILE, RECORD_FILE,
                             SUMMARY_FILE)

OVERVIEW_FILE = 'overview.html'

# Until 2026-10-15 the notebook did not pass the sigma slider to slice
# preparation, which then used its default -- records from then lack sigma
UNRECORDED_ELASTIC_SIGMA = 4.0

_MIN_MODEL_BYTES = 1_000_000          # model weights are hundreds of MB
_SIDECAR_SUFFIXES = {'.json', '.txt', '.png', '.csv', '.md', '.log', '.yaml'}
_TRAIN_NORM = {'per_source': 'per-source range', 'per_slice': 'per-slice [1, 99]',
               'auto': 'fixed range (auto)', 'manual': 'fixed range'}
_SET_HUES = (212, 28, 150, 280, 350, 95, 190, 50)


# ----------------------------------------------------------------- collect
def load_runs(runs_dir: Path) -> List[Dict[str, Any]]:
    """Every run record in *runs_dir*, oldest first (names carry the start time)."""
    runs = []
    for path in sorted(Path(runs_dir).glob(f'*/{RECORD_FILE}')):
        try:
            record = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        record.setdefault('name', path.parent.name)
        runs.append(record)
    return runs


def unrecorded_models(models_dir: Path, recorded: Sequence[str]) -> List[Dict[str, Any]]:
    """Model files without a run record, and the notes of models since deleted.

    Returns
    -------
    list of dict
        Oldest first, per model: ``name``, ``path`` (None when only its notes
        are left), ``size`` (bytes), ``modified``, ``inference_norm`` (its
        ``_norm.json`` sidecar) and ``notes`` (its ``_notes.txt``).
    """
    models_dir = Path(models_dir)
    if not models_dir.is_dir():
        return []
    files = {p.name: p for p in models_dir.iterdir()
             if p.is_file() and p.suffix.lower() not in _SIDECAR_SUFFIXES
             and p.stat().st_size >= _MIN_MODEL_BYTES}
    notes = {p.name[:-len('_notes.txt')]: p for p in models_dir.glob('*_notes.txt')}
    out = []
    for name in sorted((set(files) | set(notes)) - set(recorded)):
        path, note = files.get(name), notes.get(name)
        sidecar = models_dir / f'{name}_norm.json'
        try:
            norm = json.loads(sidecar.read_text()) if sidecar.exists() else None
        except (OSError, ValueError):
            norm = None
        out.append({
            'name': name, 'path': path,
            'size': path.stat().st_size if path else None,
            'modified': datetime.fromtimestamp((path or note).stat().st_mtime),
            'inference_norm': norm,
            'notes': note.read_text(encoding='utf-8', errors='replace') if note else None,
        })
    return out


def _test_set_key(run: Dict[str, Any]) -> Optional[Tuple]:
    crops = run.get('data', {}).get('test_crops')
    fine = run.get('test_metrics', {}).get('finetuned')
    if not crops or not fine:
        return None
    nuclei = fine.get('true_positives', 0) + fine.get('false_negatives', 0)
    return tuple(sorted(crops.items())), nuclei


def test_set_labels(runs: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Letter of each scored run's test set, in order of first use.

    Runs share a letter when they were scored on the same test crops, with
    the same slices per crop and the same number of nuclei -- only then are
    their test F1 comparable.
    """
    letters: Dict[Tuple, str] = {}
    labels = {}
    for run in runs:
        key = _test_set_key(run)
        if key is None:
            continue
        if key not in letters:
            i = len(letters)
            letters[key] = string.ascii_uppercase[i % 26] * (i // 26 + 1)
        labels[run['name']] = letters[key]
    return labels


# ----------------------------------------------------------------- format
def _e(value: Any) -> str:
    return html.escape(str(value))


def _num(value: Any, spec: str = '.3f') -> str:
    return '-' if value is None else format(value, spec)


def _when(iso: Optional[str]) -> str:
    return iso.replace('T', ' ')[:16] if iso else '-'


def _cell(main: str, *subs: str, cls: str = '') -> str:
    lines = ''.join(f'<div class="sub">{s}</div>' for s in subs if s)
    return f'<td class="{cls}"><div class="main">{main}</div>{lines}</td>'


def _tag(text: str, kind: str = '') -> str:
    return f'<span class="tag {kind}">{_e(text)}</span>'


def _chip(label: Optional[str]) -> str:
    if not label:
        return '-'
    hue = _SET_HUES[(ord(label[0]) - ord('A')) % len(_SET_HUES)]
    return f'<span class="chip" style="--hue: {hue}">{_e(label)}</span>'


def _link(run: str, file: str, text: str) -> str:
    return f'<a href="{quote(f"{run}/{file}")}">{_e(text)}</a>'


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]], cls: str = '') -> str:
    head = ''.join(f'<th>{h}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
    return f'<table class="mini {cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _panel(title: str, body: str, cls: str = '') -> str:
    """A details panel; *cls* ``'wide'`` spans the row, ``'span2'`` two columns."""
    return f'<section class="panel {cls}"><h3>{_e(title)}</h3>{body}</section>'


def _base_model(cfg: Dict[str, Any]) -> Tuple[str, str]:
    """Pretrained name, or the fine-tuned model a run continued from."""
    base = str(cfg.get('base_model') or '-')
    if '/' in base or '\\' in base:
        return _e(Path(base.replace('\\', '/')).name), 'continued fine-tune'
    return _e(base), 'pretrained' if base != '-' else ''


def inference_norm_label(norm: Optional[Dict[str, Any]]) -> str:
    """How inference normalizes a volume for a model, from its sidecar."""
    if not norm:
        return 'no sidecar: per-image [1, 99]'
    if norm.get('method') == 'tissue':
        lo, hi = norm.get('percentiles', [1, 99])
        return f'per-volume tissue range [{lo:g}, {hi:g}]'
    if norm.get('lowhigh'):
        lo, hi = norm['lowhigh']
        return f'fixed range [{lo:g}, {hi:g}]'
    return json.dumps(norm)


def _train_norm(cfg: Dict[str, Any]) -> str:
    label = _TRAIN_NORM.get(cfg.get('normalization_mode'), cfg.get('normalization_mode'))
    lowhigh = cfg.get('normalize', {}).get('lowhigh') if isinstance(cfg.get('normalize'),
                                                                     dict) else None
    if lowhigh:
        label += f' [{lowhigh[0]:g}, {lowhigh[1]:g}]'
    return _e(label or '-')


def _augmentation(sp: Dict[str, Any], data: Dict[str, Any]) -> Tuple[str, List[str]]:
    if not sp:
        return '-', []
    if not sp.get('elastic_augment'):
        return 'none', ['Cellpose per-epoch only']
    sigma = sp.get('elastic_sigma', UNRECORDED_ELASTIC_SIGMA)
    # records from before the planes were recorded: copies of the used planes
    planes = data.get('elastic_planes') or 'used planes'
    what = ('planes in between' if planes == 'in between'
            else 'copies of used planes')
    n = data.get('n_elastic_slices')
    return (f'elastic &alpha; {sp.get("elastic_alpha", 0):g}, &sigma; {sigma:g}',
            [what + (f', {n} slices' if n else '')])


def _kept(run: Dict[str, Any]) -> str:
    kept = next((c['checkpoint'] for c in run.get('checkpoints') or [] if c.get('kept')),
                None)
    if kept:
        return f'kept {kept}'
    if run.get('checkpoint_note'):
        return 'kept checkpoint unknown'
    return ''


# ----------------------------------------------------------------- rows
def _summary_row(i: int, run: Dict[str, Any], label: Optional[str], best: bool) -> str:
    cfg, data = run.get('config', {}), run.get('data', {})
    sp, tm = run.get('slice_params', {}), run.get('test_metrics', {})
    fine, base = tm.get('finetuned', {}), tm.get('baseline', {})

    tags = []
    status = str(run.get('status', '?'))
    if status != 'completed':
        tags.append(_tag(status.split(':')[0], 'warn'))
    if run.get('model_path') and not Path(run['model_path']).exists():
        tags.append(_tag('model file deleted', 'warn'))
    if run.get('reconstructed'):
        tags.append(_tag('reconstructed'))
    duration = run.get('duration_min')
    model = _cell(
        f'<button class="toggle" type="button" aria-expanded="false" '
        f'aria-controls="detail-{i}">{_e(run["name"])}</button>',
        _when(run.get('started')) + (f' &middot; {duration:.0f} min'
                                     if duration is not None else ''),
        ' '.join(tags))

    base_name, base_kind = _base_model(cfg)
    n_train, n_test = len(data.get('train_crops', {})), len(data.get('test_crops', {}))
    excluded = len(data.get('excluded') or {})
    crops = _cell(f'{n_train} / {n_test} crops',
                  f'{data.get("n_train_slices", "-")} / {data.get("n_test_slices", "-")} '
                  f'slices', f'{excluded} crops excluded' if excluded else '',
                  cls='num')
    slices = _cell(f'Z spacing {sp.get("min_z_spacing", "-")}',
                   f'min masks {sp.get("min_masks_per_slice", "-")}',
                   f'test share {sp["test_fraction"]:.0%}' if 'test_fraction' in sp else '')
    aug_main, aug_subs = _augmentation(sp, data)
    lr = cfg.get('learning_rate')
    training = _cell(
        f'{cfg.get("n_epochs", "-")} epochs &times; {cfg.get("nimg_per_epoch") or "all"} img',
        f'LR {_num(lr, ".0e")}, batch {cfg.get("batch_size", "-")}, '
        f'WD {cfg.get("weight_decay", "-")}',
        _train_norm(cfg), _e(_kept(run)))

    n_nuclei = (fine.get('true_positives', 0) + fine.get('false_negatives', 0)) if fine else 0
    test_set = _cell(_chip(label), f'{n_test} crops, {n_nuclei} nuclei' if label else '')
    if fine:
        f1 = _cell(f'{fine["f1"]:.3f}' + (' ' + _tag('best', 'good') if best else ''),
                   f'baseline {_num(base.get("f1"))}',
                   f'P {_num(fine.get("precision"))} &middot; R {_num(fine.get("recall"))}',
                   cls='num')
        delta = tm.get('improvement')
        d_f1 = _cell(_num(delta, '+.3f'), cls='num ' + ('good' if (delta or 0) > 0 else 'bad'))
    else:
        f1, d_f1 = _cell('-'), _cell('-')
    cells = [model, _cell(base_name, base_kind), crops, slices,
             _cell(aug_main, *aug_subs), training, test_set, f1, d_f1]
    return f'<tr class="run{" best" if best else ""}">{"".join(cells)}</tr>'


def _detail_row(i: int, run: Dict[str, Any], runs_dir: Path, n_cols: int) -> str:
    name, cfg = run['name'], run.get('config', {})
    tm, panels, stack = run.get('test_metrics', {}), [], []
    fine, base = tm.get('finetuned'), tm.get('baseline', {})

    if fine:
        metrics = [('precision', '.3f'), ('recall', '.3f'), ('f1', '.3f'),
                   ('mean_iou', '.3f'), ('true_positives', 'd'),
                   ('false_positives', 'd'), ('false_negatives', 'd')]
        names = {'f1': 'F1', 'mean_iou': 'mean IoU', 'true_positives': 'matched',
                 'false_positives': 'false detections', 'false_negatives': 'missed'}
        rows = [[names.get(k, k), _num(base.get(k), f), _num(fine.get(k), f)]
                for k, f in metrics]
        thresholds = (f'flow {_num(cfg.get("eval_flow_threshold"), "g")}, cellprob '
                      f'{_num(cfg.get("eval_cellprob_threshold"), ".2g")}')
        stack.append(_panel('Test metrics', _table(['', 'baseline', 'fine-tuned'], rows, 'num')
                             + f'<p class="sub">thresholds {thresholds}; inference '
                             f'normalization: {_e(inference_norm_label(run.get("inference_norm")))}'
                             f'</p>'))
    per_source, per_source_panel = tm.get('per_source') or {}, ''
    if per_source:
        rows = [[_e(src), str(v.get('n_gt', '-')), _num(v.get('baseline_f1')),
                 _num(v.get('finetuned_f1')),
                 _num((v.get('finetuned_f1') or 0) - (v.get('baseline_f1') or 0), '+.3f')]
                for src, v in sorted(per_source.items())]
        per_source_panel = _panel('Test F1 per source',
                                  _table(['source', 'nuclei', 'baseline', 'fine-tuned',
                                          'change'], rows, 'num'), 'span2')
    checkpoints, checkpoint_panel = run.get('checkpoints') or [], ''
    if checkpoints:
        best_f1 = max(c.get('f1', 0) for c in checkpoints)
        rows = [[_e(c['checkpoint']) + (' ' + _tag('kept', 'good') if c.get('kept') else ''),
                 _num(c.get('precision')), _num(c.get('recall')),
                 f'<b>{_num(c.get("f1"))}</b>' if c.get('f1') == best_f1 else _num(c.get('f1'))]
                for c in checkpoints]
        checkpoint_panel = _panel('Checkpoints (test set)',
                                  _table(['epoch', 'P', 'R', 'F1'], rows, 'num scroll'))
    env = run.get('environment', {})
    facts = [('started', _when(run.get('started'))), ('finished', _when(run.get('finished'))),
             ('status', _e(run.get('status', '-'))),
             ('environment', _e(', '.join(f'{k} {v}' for k, v in env.items()) or '-')),
             ('model', _e(run.get('model_path', '-')))]
    notes = [(k.replace('_', ' '), _e(run[k])) for k in ('reconstructed', 'checkpoint_note')
             if run.get(k)]
    files = [_link(name, f, f) for f in (SUMMARY_FILE, LOG_FILE, RECORD_FILE, METRICS_FILE)
             if (runs_dir / name / f).exists()]
    body = ''.join(f'<dt>{k}</dt><dd>{v}</dd>' for k, v in facts + notes)
    if files:
        body += f'<dt>files</dt><dd>{" &middot; ".join(files)}</dd>'
    stack.append(_panel('Run', f'<dl>{body}</dl>'))
    panels = [f'<div class="stack">{"".join(stack)}</div>', per_source_panel, checkpoint_panel]
    post_hoc = (run.get('post_hoc_evaluation') or {}).get('f1_at_iou') or {}
    if post_hoc:
        ious = sorted({iou for v in post_hoc.values() for iou in v}, key=float)
        rows = [[_e(setting)] + [_num(v.get(iou)) for iou in ious]
                for setting, v in post_hoc.items()]
        panels.append(_panel(f'Post-hoc evaluation '
                             f'({run["post_hoc_evaluation"].get("date", "")})',
                             _table(['model, thresholds'] + [f'F1 @ IoU {iou}' for iou in ious],
                                    rows, 'num'), 'wide'))
    if (runs_dir / name / CURVE_FILE).exists():
        panels.append(_panel('Training curve',
                             f'<a href="{quote(f"{name}/{CURVE_FILE}")}"><img loading="lazy" '
                             f'src="{quote(f"{name}/{CURVE_FILE}")}" '
                             f'alt="training curve of {_e(name)}"></a>', 'wide'))
    return (f'<tr class="detail" id="detail-{i}" hidden><td colspan="{n_cols}">'
            f'<div class="panels">{"".join(panels)}</div></td></tr>')


_HEADERS = ['Model', 'Base', 'Crops / slices<div class="sub">train / test</div>',
            'Slice generation', 'Augmentation', 'Training', 'Test set', 'Test F1', '&Delta;F1']


def _models_table(runs: List[Dict[str, Any]], runs_dir: Path) -> str:
    labels = test_set_labels(runs)
    # the best model of each test set that more than one model was scored on
    by_set: Dict[str, List[Tuple[float, str]]] = {}
    for run in runs:
        f1 = run.get('test_metrics', {}).get('finetuned', {}).get('f1')
        if run['name'] in labels and f1 is not None:
            by_set.setdefault(labels[run['name']], []).append((f1, run['name']))
    best_names = {max(scored)[1] for scored in by_set.values() if len(scored) > 1}
    rows = []
    for i, run in enumerate(reversed(runs)):              # newest first
        rows.append(_summary_row(i, run, labels.get(run['name']), run['name'] in best_names))
        rows.append(_detail_row(i, run, runs_dir, len(_HEADERS)))
    head = ''.join(f'<th>{h}</th>' for h in _HEADERS)
    return (f'<div class="scroll-x"><table class="models"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _no_model_table(runs: List[Dict[str, Any]]) -> str:
    rows = []
    for run in reversed(runs):
        cfg = run.get('config', {})
        rows.append([f'<span class="mono">{_e(run["name"])}</span>',
                     _e(str(run.get('status', '?')).split(':')[0]), _when(run.get('started')),
                     _num(run.get('duration_min'), '.0f') + ' min',
                     _base_model(cfg)[0] if cfg else '-',
                     f'{cfg["n_epochs"]} epochs' if cfg.get('n_epochs') else '-'])
    return _table(['Run', 'Status', 'Started', 'Duration', 'Base', 'Training'], rows)


def _legacy_table(models: List[Dict[str, Any]]) -> str:
    rows = []
    for m in reversed(models):
        notes = (f'<details><summary>notes</summary><pre>{_e(m["notes"])}</pre></details>'
                 if m['notes'] else '-')
        rows.append([f'<span class="mono">{_e(m["name"])}</span>'
                     + ('' if m['path'] else ' ' + _tag('model file deleted', 'warn')),
                     m['modified'].strftime('%Y-%m-%d %H:%M'),
                     f'{m["size"] / 1e9:.2f} GB' if m['size'] else '-',
                     _e(inference_norm_label(m['inference_norm'])), notes])
    return _table(['Model', 'Saved', 'Size', 'Inference normalization', 'Notes'], rows)


# ----------------------------------------------------------------- page
def render_overview(runs_dir: Path, models_dir: Optional[Path] = None) -> str:
    """The overview page as HTML (see :func:`write_overview`)."""
    runs_dir = Path(runs_dir)
    models_dir = Path(models_dir) if models_dir else runs_dir.parent / 'models'
    runs = load_runs(runs_dir)
    trained = [r for r in runs if r.get('model_path')]
    unfinished = [r for r in runs if not r.get('model_path')]
    legacy = unrecorded_models(models_dir, [r['name'] for r in runs])

    sections = [_models_table(trained, runs_dir) if trained
                else '<p class="sub">No recorded model yet.</p>']
    if legacy:
        sections.append(
            '<h2>Models without a run record</h2><p class="lede">Trained before runs were '
            'recorded (2026-10-09) and before the train/test split was fixed, so data and '
            'settings are unknown and they may have trained on the current test crops: '
            'their scores on it are not comparable.</p>' + _legacy_table(legacy))
    if unfinished:
        sections.append('<h2>Runs without a model</h2>' + _no_model_table(unfinished))

    n_sets = len(set(test_set_labels(trained).values()))
    return _PAGE.substitute(
        n_models=len(trained) + sum(1 for m in legacy if m['path']),
        generated=datetime.now().strftime('%Y-%m-%d %H:%M'),
        runs_dir=_e(runs_dir.resolve()), n_sets=n_sets,
        body='\n'.join(sections))


def write_overview(runs_dir: Path, models_dir: Optional[Path] = None) -> Path:
    """Write ``<runs_dir>/overview.html`` -- every trained model, one row each.

    Parameters
    ----------
    runs_dir : Path
        Folder of the run records (``<model>/run.json``).
    models_dir : Path, optional
        Folder of the model files, searched for models without a record;
        default ``<runs_dir>/../models``.

    Returns
    -------
    Path
        The written page.
    """
    out = Path(runs_dir) / OVERVIEW_FILE
    tmp = out.with_suffix('.html.tmp')
    tmp.write_text(render_overview(runs_dir, models_dir), encoding='utf-8')
    tmp.replace(out)
    return out


_PAGE = string.Template("""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nuclei models</title>
<style>
:root {
  --bg: #f7f7f5; --surface: #ffffff; --text: #1d1d1f; --muted: #6b6b72;
  --line: #e3e3df; --hover: #f1f1ee; --accent: #2f62c8;
  --good: #1a7f37; --bad: #b42318; --warn-bg: #fff4e0; --warn: #8a5300;
  --chip-l: 90%; --chip-text-l: 28%;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #141416; --surface: #1c1c1f; --text: #ececef; --muted: #9a9aa3;
    --line: #2d2d32; --hover: #232327; --accent: #8fb0ff;
    --good: #58c472; --bad: #ff7b72; --warn-bg: #3a2a10; --warn: #f3c178;
    --chip-l: 26%; --chip-text-l: 84%;
  }
}
:root[data-theme="dark"] {
  --bg: #141416; --surface: #1c1c1f; --text: #ececef; --muted: #9a9aa3;
  --line: #2d2d32; --hover: #232327; --accent: #8fb0ff;
  --good: #58c472; --bad: #ff7b72; --warn-bg: #3a2a10; --warn: #f3c178;
  --chip-l: 26%; --chip-text-l: 84%;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
main { max-width: 1480px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 22px; margin: 0 0 4px; font-weight: 650; letter-spacing: -0.01em; }
h2 { font-size: 16px; margin: 40px 0 6px; font-weight: 650; }
h3 { font-size: 12px; margin: 0 0 8px; font-weight: 600; color: var(--muted);
     text-transform: uppercase; letter-spacing: 0.04em; }
.lede { color: var(--muted); margin: 0 0 16px; max-width: 900px; }
.lede .mono { overflow-wrap: anywhere; }
.bar { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin: 0 0 16px; }
.bar button {
  font: inherit; font-size: 13px; padding: 4px 12px; border-radius: 6px; cursor: pointer;
  border: 1px solid var(--line); background: var(--surface); color: var(--text);
}
.bar button:hover { background: var(--hover); }
.scroll-x { overflow-x: auto; border: 1px solid var(--line); border-radius: 10px;
            background: var(--surface); }
table { border-collapse: collapse; width: 100%; }
table.models th {
  position: sticky; top: 0; background: var(--surface); text-align: left;
  font-size: 12px; font-weight: 600; color: var(--muted); padding: 10px 12px;
  border-bottom: 1px solid var(--line); white-space: nowrap; vertical-align: bottom;
}
table.models td { padding: 10px 12px; border-top: 1px solid var(--line); vertical-align: top; }
table.models tr.run { cursor: pointer; }
table.models tr.run:hover td { background: var(--hover); }
table.models tr.detail > td { background: var(--bg); padding: 16px; }
.main { white-space: nowrap; }
.sub { color: var(--muted); font-size: 12px; white-space: nowrap; }
td.num .main, .mini.num td { font-variant-numeric: tabular-nums; }
td.num .main { font-weight: 600; }
td.good .main { color: var(--good); }
td.bad .main { color: var(--bad); }
.mono, button.toggle { font-family: ui-monospace, "Cascadia Mono", Consolas, monospace; }
button.toggle {
  font-size: 13px; font-weight: 600; color: var(--text); background: none; border: 0;
  padding: 0; cursor: pointer; text-align: left;
}
button.toggle::before {
  content: ""; display: inline-block; width: 0; height: 0; margin: 0 8px 1px 0;
  border-left: 5px solid var(--muted); border-top: 4px solid transparent;
  border-bottom: 4px solid transparent; transition: transform 0.15s;
}
button.toggle[aria-expanded="true"]::before { transform: rotate(90deg); }
button.toggle:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.tag {
  display: inline-block; font-size: 11px; line-height: 16px; padding: 0 6px;
  border-radius: 4px; background: var(--hover); color: var(--muted); margin-top: 2px;
}
.tag.warn { background: var(--warn-bg); color: var(--warn); }
.tag.good { background: transparent; color: var(--good); border: 1px solid var(--good); }
.chip {
  display: inline-block; min-width: 22px; text-align: center; font-weight: 700;
  border-radius: 5px; padding: 0 6px;
  background: hsl(var(--hue), 70%, var(--chip-l)); color: hsl(var(--hue), 60%, var(--chip-text-l));
}
.panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }
.panel { background: var(--surface); border: 1px solid var(--line); border-radius: 8px;
         padding: 12px 14px; min-width: 0; }
.panel.wide { grid-column: 1 / -1; }
@media (min-width: 1100px) { .panel.span2 { grid-column: span 2; } }
.stack { display: flex; flex-direction: column; gap: 14px; min-width: 0; }
.panel img { max-width: min(100%, 1100px); height: auto; display: block; border-radius: 4px; }
.panel p.sub { white-space: normal; margin: 8px 0 0; }
table.mini { font-size: 13px; width: 100%; }
table.mini td:first-child { overflow-wrap: anywhere; }
table.mini th { text-align: left; font-weight: 600; color: var(--muted); font-size: 12px;
                padding: 4px 10px 4px 0; border-bottom: 1px solid var(--line); }
table.mini td { padding: 3px 10px 3px 0; border-bottom: 1px solid var(--line); }
table.mini.num td + td, table.mini.num th + th { text-align: right; }
table.mini.scroll { display: block; max-height: 300px; overflow-y: auto; }
section > table.mini, h2 + table.mini, .lede + table.mini {
  background: var(--surface); border: 1px solid var(--line); border-radius: 8px;
}
h2 + table.mini td, .lede + table.mini td, h2 + table.mini th, .lede + table.mini th {
  padding: 8px 12px; vertical-align: top;
}
dl { display: grid; grid-template-columns: max-content 1fr; gap: 4px 12px; margin: 0;
     font-size: 13px; }
dt { color: var(--muted); }
dd { margin: 0; overflow-wrap: anywhere; }
a { color: var(--accent); }
details summary { cursor: pointer; color: var(--accent); }
pre { font-size: 12px; white-space: pre-wrap; margin: 8px 0 0; }
</style>
</head>
<body>
<main>
<h1>Nuclei models</h1>
<p class="lede">$n_models trained models &middot; generated $generated &middot;
<span class="mono">$runs_dir</span></p>
<p class="lede">Test F1: the fine-tuned model on its run's held-out test slices; baseline:
the base model on the same slices. Scores compare only within one test set
(same letter: the same crops, slices and nuclei; $n_sets sets so far) -- in a set
shared by several models the best is marked. Click a row for its details.</p>
<div class="bar">
  <button type="button" data-expand="true">Expand all</button>
  <button type="button" data-expand="false">Collapse all</button>
</div>
$body
</main>
<script>
(function () {
  function toggle(button, open) {
    var detail = document.getElementById(button.getAttribute('aria-controls'));
    button.setAttribute('aria-expanded', open ? 'true' : 'false');
    detail.hidden = !open;
  }
  document.querySelectorAll('tr.run').forEach(function (row) {
    var button = row.querySelector('button.toggle');
    row.addEventListener('click', function (event) {
      if (event.target.closest('a')) { return; }
      toggle(button, button.getAttribute('aria-expanded') !== 'true');
    });
  });
  document.querySelectorAll('[data-expand]').forEach(function (b) {
    b.addEventListener('click', function () {
      var open = b.getAttribute('data-expand') === 'true';
      document.querySelectorAll('button.toggle').forEach(function (t) { toggle(t, open); });
    });
  });
})();
</script>
</body>
</html>
""")
