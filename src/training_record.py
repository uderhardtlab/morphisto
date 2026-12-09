"""
src/training_record.py
Everything one Cellpose fine-tuning run produces, kept on disk so it can be
read, copied and compared after the notebook output is gone::

    <runs_dir>/<model name>/
        log.txt             all printed output of the run, plus Cellpose's own
                            log (per-epoch losses, learning rate, timing)
        run.json            configuration, data split, losses, learning-rate
                            schedule, checkpoint scores and test metrics
        test_metrics.csv    one row per test slice and model (baseline and
                            fine-tuned): TP / FP / FN / IoU, crop and source
        training_curve.png  loss curve and test-metric bars
        summary.txt         the run in a few lines (:func:`run_summary`)
    <runs_dir>/overview.html  every model, one row each (:mod:`training_overview`)

The record is written as the run goes -- the log line by line, ``run.json`` on
every update -- so a crash or a dead kernel still leaves what happened so far.

Used by the training cell of ``notebooks/morphisto/E_nuclear_segmentation.ipynb``.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import textwrap
import traceback
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from crop_training import crop_source

LOG_FILE = 'log.txt'
RECORD_FILE = 'run.json'
METRICS_FILE = 'test_metrics.csv'
CURVE_FILE = 'training_curve.png'
SUMMARY_FILE = 'summary.txt'
_METRIC_COLUMNS = ['model', 'image', 'crop', 'source', 'n_gt', 'n_pred', 'tp', 'fp',
                   'fn', 'mean_iou']


class _Tee:
    """Write-through copy of a text stream into the run log."""

    def __init__(self, stream, log) -> None:
        self._stream, self._log = stream, log

    def write(self, text: str) -> int:
        self._log.write(text)
        return self._stream.write(text)

    def flush(self) -> None:
        self._log.flush()
        self._stream.flush()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


def _jsonable(obj: Any) -> Any:
    """``json.dump`` fallback for numpy values, paths and sets."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f'{type(obj).__name__} is not JSON serializable')


def _f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0


def slice_crop(image: str) -> str:
    """Crop a training slice was cut from: ``.../repair_x_z03.tif`` -> ``repair_x``."""
    return Path(image).stem.rsplit('_z', 1)[0]


class TrainingRun:
    """On-disk record of one fine-tuning run; a context manager for its log.

    Parameters
    ----------
    run_dir : Path
        Folder of the run, named like the model it produces.

    Examples
    --------
    >>> with TrainingRun.start(runs_dir, 'nuclei_finetuned') as run:
    ...     run.update(config={...})
    ...     fine_tune_cellpose(..., run=run)
    """

    def __init__(self, run_dir: Path) -> None:
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = self.dir.name
        self.log_path = self.dir / LOG_FILE
        self.json_path = self.dir / RECORD_FILE
        self.metrics_path = self.dir / METRICS_FILE
        self.curve_path = self.dir / CURVE_FILE
        self.summary_path = self.dir / SUMMARY_FILE
        self.record: Dict[str, Any] = {'name': self.name, 'status': 'created'}
        self._log = None

    @classmethod
    def start(cls, runs_dir: Path, prefix: str) -> 'TrainingRun':
        """New run in *runs_dir*, named ``<prefix>_<YYYYmmdd_HHMM>`` (made unique)."""
        stem = f'{prefix}_{datetime.now():%Y%m%d_%H%M}'
        runs_dir = Path(runs_dir)
        name, n = stem, 1
        while (runs_dir / name).exists():
            n += 1
            name = f'{stem}_{n}'
        return cls(runs_dir / name)

    # ------------------------------------------------------------- record
    def update(self, **sections: Any) -> None:
        """Merge *sections* into the record and rewrite ``run.json``."""
        self.record.update(sections)
        tmp = self.json_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(self.record, indent=2, default=_jsonable),
                       encoding='utf-8')
        os.replace(tmp, self.json_path)

    def record_losses(self, train_losses: Sequence[float],
                      test_losses: Optional[Sequence[float]],
                      lr: Sequence[float]) -> None:
        """Per-epoch losses and learning rate.

        Epochs are Cellpose's 0-based indices, as in its log and checkpoint
        names; it computes the test loss only on some epochs (0, 5, every
        10th) and returns 0 for the rest, which are left out here.
        """
        test = np.asarray(test_losses if test_losses is not None else [], float)
        epochs = np.flatnonzero(test > 0)
        self.update(losses={
            'train': [float(v) for v in train_losses],
            'test': {'epoch': epochs.tolist(), 'loss': test[epochs].tolist()},
            'lr': [float(v) for v in lr],
        })

    def record_test_metrics(self, comparison: Dict[str, Any]) -> None:
        """Baseline vs fine-tuned test metrics: totals and a per-source summary in
        ``run.json``, every slice in ``test_metrics.csv``."""
        sources = self.record.get('data', {}).get('sources', {})
        rows: List[Dict[str, Any]] = []
        totals: Dict[str, Dict[str, np.ndarray]] = {}
        summary: Dict[str, Any] = {}
        for model in ('baseline', 'finetuned'):
            metrics = dict(comparison[model])
            per_image = metrics.pop('per_image', [])
            summary[model] = metrics
            by_source: Dict[str, np.ndarray] = defaultdict(lambda: np.zeros(3, int))
            for r in per_image:
                crop = slice_crop(r['image'])
                source = sources.get(crop, '')
                rows.append({'model': model, 'image': Path(r['image']).name, 'crop': crop,
                             'source': source, **{k: r[k] for k in _METRIC_COLUMNS[4:]}})
                by_source[source] += (r['tp'], r['fp'], r['fn'])
            totals[model] = by_source
        summary['improvement'] = comparison.get('improvement')
        summary['per_source'] = {
            source: {'baseline_f1': _f1(*totals['baseline'].get(source, (0, 0, 0))),
                     'finetuned_f1': _f1(*counts),
                     'n_gt': int(counts[0] + counts[2])}
            for source, counts in sorted(totals['finetuned'].items())}
        with open(self.metrics_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=_METRIC_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        self.update(test_metrics=summary)

    # ------------------------------------------------------------- log
    def __enter__(self) -> 'TrainingRun':
        self._log = open(self.log_path, 'a', encoding='utf-8', buffering=1)
        self._stdout = sys.stdout
        sys.stdout = _Tee(self._stdout, self._log)
        # Cellpose logs epochs at INFO through its own handlers, which hold the
        # original stdout -- a handler of our own puts them in the log too
        self._handler = logging.StreamHandler(self._log)
        self._handler.setFormatter(logging.Formatter('%(asctime)s %(name)s: %(message)s',
                                                     '%H:%M:%S'))
        self._cellpose = logging.getLogger('cellpose')
        self._cellpose_level = self._cellpose.level
        self._cellpose.addHandler(self._handler)
        if self._cellpose.getEffectiveLevel() > logging.INFO:
            self._cellpose.setLevel(logging.INFO)
        self._started = datetime.now()
        self.update(status='running', started=self._started.isoformat(timespec='seconds'),
                    environment=_environment())
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self._log.write(''.join(traceback.format_exception(exc_type, exc, tb)))
        sys.stdout = self._stdout
        self._cellpose.removeHandler(self._handler)
        self._cellpose.setLevel(self._cellpose_level)
        self._log.close()
        finished = datetime.now()
        if exc_type is None:
            status = 'completed' if 'model_path' in self.record else 'no model'
        elif issubclass(exc_type, KeyboardInterrupt):
            status = 'stopped'
        else:
            status = f'failed: {exc_type.__name__}: {exc}'
        self.update(status=status, finished=finished.isoformat(timespec='seconds'),
                    duration_min=round((finished - self._started).total_seconds() / 60, 1))
        self.summary_path.write_text(run_summary(self.dir), encoding='utf-8')
        try:                                  # every model on one page, this run included
            from training_overview import write_overview
            write_overview(self.dir.parent)
        except Exception:                     # noqa: BLE001 - never fail a finished run
            logging.getLogger(__name__).exception('could not write the model overview')
        return False


def _environment() -> Dict[str, Any]:
    from importlib import metadata

    env: Dict[str, Any] = {'python': sys.version.split()[0]}
    try:
        env['cellpose'] = metadata.version('cellpose')
    except metadata.PackageNotFoundError:
        pass
    try:
        import torch
        env['torch'] = torch.__version__
        if torch.cuda.is_available():
            env['gpu'] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return env


def describe_training_data(crops_dir: Path, train_dir: Path, test_dir: Path) -> Dict[str, Any]:
    """The prepared split: slices per crop on each side, every crop's source,
    and the elastic slices among the training slices -- their number and
    whether they are deformed copies of used planes or the planes in between.

    Read from the slice folders, which slice preparation overwrites on the next
    run -- recording them is the only way to know later what a model saw.
    """
    import tifffile

    def per_crop(d: Path) -> Dict[str, int]:
        counts: Dict[str, int] = defaultdict(int)
        for p in sorted(Path(d).glob('*_masks.tif')):
            counts[slice_crop(str(p).replace('_masks', ''))] += 1
        return dict(counts)

    train, test = per_crop(train_dir), per_crop(test_dir)
    sources = {}
    for name in sorted({*train, *test}):
        meta_path = Path(crops_dir) / f'{name}_meta.json'
        img_path = Path(crops_dir) / f'{name}_img.tif'
        try:
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        except (OSError, ValueError):
            meta = {}
        dtype = None
        if img_path.exists():
            with tifffile.TiffFile(img_path) as tf:
                dtype = tf.series[0].dtype
        sources[name] = crop_source(name, meta.get('source'), dtype)
    elastic = [p.name[:-len('_elastic_masks.tif')]
               for p in Path(train_dir).glob('*_elastic_masks.tif')]
    copies = any((Path(train_dir) / f'{stem}_masks.tif').exists() for stem in elastic)
    return {'train_crops': train, 'test_crops': test, 'sources': sources,
            'n_train_slices': sum(train.values()), 'n_test_slices': sum(test.values()),
            'n_elastic_slices': len(elastic),
            'elastic_planes': ('used planes' if copies else 'in between') if elastic else None}


def run_summary(run_dir: Path) -> str:
    """A recorded run in a few plain-text lines: data, settings, test scores,
    checkpoints and where its files are."""
    run_dir = Path(run_dir).resolve()
    r = json.loads((run_dir / RECORD_FILE).read_text(encoding='utf-8'))
    cfg, data, sp = r.get('config', {}), r.get('data', {}), r.get('slice_params', {})
    tm, checkpoints = r.get('test_metrics', {}), r.get('checkpoints') or []

    head = f"{r.get('name', run_dir.name)}  {r.get('status', '?')}"
    if r.get('duration_min') is not None:
        head += f"  ({r['duration_min']:.0f} min)"
    lines = [head]
    if data:
        line = (f"{len(data.get('train_crops', {}))} train / "
                f"{len(data.get('test_crops', {}))} test crops, "
                f"{data.get('n_train_slices', '?')} / {data.get('n_test_slices', '?')} slices")
        if sp:
            line += (f" (min masks {sp.get('min_masks_per_slice')}, Z spacing "
                     f"{sp.get('min_z_spacing')}, elastic "
                     f"{'on' if sp.get('elastic_augment') else 'off'})")
        lines.append(f"  data         {line}")
    if cfg:
        lr = cfg.get('learning_rate')
        lines.append(f"  training     {cfg.get('base_model', '?')}, "
                     f"{cfg.get('n_epochs', '?')} epochs x "
                     f"{cfg.get('nimg_per_epoch') or 'all'} images, "
                     f"LR {f'{lr:.0e}' if lr is not None else '?'}, "
                     f"batch {cfg.get('batch_size', '?')}, "
                     f"normalization {cfg.get('normalization_mode', '?')}")
    if tm.get('finetuned'):
        base, fine = tm.get('baseline', {}), tm['finetuned']
        lines.append(f"  test F1      {base.get('f1', float('nan')):.3f} baseline -> "
                     f"{fine['f1']:.3f} fine-tuned ({tm.get('improvement') or 0:+.3f})")
        lines.append(f"               precision {fine['precision']:.3f}, recall "
                     f"{fine['recall']:.3f}: {fine.get('false_negatives', '?')} missed, "
                     f"{fine.get('false_positives', '?')} false detections")
    if checkpoints:
        kept = next((c['checkpoint'] for c in checkpoints if c.get('kept')), '?')
        scores = ', '.join(f"{c['checkpoint']} {c['f1']:.3f}" for c in checkpoints)
        lines.append(textwrap.fill(f'{scores}  (kept {kept})', 88,
                                   initial_indent='  checkpoints  ',
                                   subsequent_indent=' ' * 15))
    lines.append(f"  record       {run_dir}")
    if r.get('model_path'):
        lines.append(f"  model        {r['model_path']}")
    return '\n'.join(lines) + '\n'


def latest_run(runs_dir: Path) -> Optional[Path]:
    """Most recently started run folder, or None."""
    runs = [d for d in Path(runs_dir).glob('*') if (d / RECORD_FILE).exists()]
    return max(runs, key=lambda d: d.name) if runs else None


def format_run_table(runs_dir: Path) -> str:
    """Every recorded run as one plain-text line: data, settings, test F1."""
    lines = [f"{'run':36s} {'status':10s} {'base':22s} {'epochs':>11s} {'slices':>9s} "
             f"{'base F1':>8s} {'new F1':>7s} {'dF1':>7s}  kept"]
    for d in sorted(Path(runs_dir).glob('*')):
        if not (d / RECORD_FILE).exists():
            continue
        r = json.loads((d / RECORD_FILE).read_text(encoding='utf-8'))
        cfg, data, tm = r.get('config', {}), r.get('data', {}), r.get('test_metrics', {})
        epochs = f"{cfg.get('n_epochs', '?')}x{cfg.get('nimg_per_epoch') or 'all'}"
        slices = f"{data.get('n_train_slices', '?')}/{data.get('n_test_slices', '?')}"
        f1s = [tm.get(m, {}).get('f1') for m in ('baseline', 'finetuned')]
        f1_txt = [f'{v:.3f}' if v is not None else '-' for v in f1s]
        d_f1 = f"{tm['improvement']:+.3f}" if tm.get('improvement') is not None else '-'
        kept = next((c['checkpoint'] for c in r.get('checkpoints', []) if c.get('kept')),
                    '-')
        status = r.get('status', '?').split(':')[0]
        lines.append(f"{r.get('name', d.name):36s} {status:10s} "
                     f"{str(cfg.get('base_model', '?'))[:22]:22s} {epochs:>11s} "
                     f"{slices:>9s} {f1_txt[0]:>8s} {f1_txt[1]:>7s} {d_f1:>7s}  {kept}")
    return '\n'.join(lines)
