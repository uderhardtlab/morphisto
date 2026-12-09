"""
scripts/migrate_step_letters.py
Moves results made before the step letters changed (2026-12-09) to the new
names -- once per data folder, and once per machine for the repository.

Image restoration became its own step D; the steps after it moved one letter
on (D nuclear segmentation -> E, ..., I comparative analysis -> J).  Each
notebook keeps its results in ``<data folder>/<notebook>/``, so the folders
carry the old names, and the lineage files and label ledger record the old
stage codes (``D-auto``, ``D-repair``, ``E``, ``F``, ``D-crop``).

Usage::

    python scripts/migrate_step_letters.py "<data folder>" ["<data folder>" ...]
    python scripts/migrate_step_letters.py --repo          # src/*.json, results/
    python scripts/migrate_step_letters.py --dry-run ...   # only list the changes

In a data folder it

1. renames the notebooks' results folders (``D_nuclear_segmentation`` ->
   ``E_nuclear_segmentation``, ...); when the new folder exists already the
   old one's files move into it, a name taken in both is left in the old
   folder and listed;
2. renames label files named with a stage code (``<sample>_D-auto_<hash>.tif``
   and the files beside it);
3. rewrites the old names and codes recorded in the text files (``.json``,
   ``.jsonl``, ``.csv``, ``.html``, ``.txt``, ``.md``): paths, run records,
   the ``stage`` of lineage files, chains and ledgers;
4. leaves ``.morphisto_step_letters`` behind, so a second run changes nothing.

``--repo`` does the same for the repository of this machine: the remembered
loads in ``src/*.json`` (``D_nuclear_segmentation_inputs.json`` ->
``E_nuclear_segmentation_inputs.json``, ...), the crops ledger and the ranker
folder (``results/label_suspects``) and the crop sidecars
(``results/repair_training_crops``).

Images (``.tif``, ``.ims``, ``.npz``, ...) are only renamed, never rewritten.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from datetime import datetime
from pathlib import Path

# old notebook name -> new (the results folder of each notebook bears its name)
NOTEBOOKS = {
    'C_image_restoration': 'D_image_restoration',
    'D_nuclear_segmentation': 'E_nuclear_segmentation',
    'D+_repair_labels': 'E+_repair_labels',
    'E_nuclear_classification': 'F_nuclear_classification',
    'F_cell_segmentation': 'G_cell_segmentation',
    'G_morphology_analysis_v2': 'H_morphology_analysis_v2',
    'G_morphology_analysis': 'H_morphology_analysis',
    'H_cytometry_analysis': 'I_cytometry_analysis',
    'I_comparative_analysis': 'J_comparative_analysis',
}
# lineage stage codes (label_lineage.STAGES, crop_ledger.STAGE)
STAGES = {'D-auto': 'E-auto', 'D-repair': 'E-repair', 'D-crop': 'E-crop',
          'E': 'F', 'F': 'G'}
# codes that are safe to replace anywhere in text (single letters are not)
CODES = {old: new for old, new in STAGES.items() if '-' in old}
MARKER = '.morphisto_step_letters'
TEXT_SUFFIXES = {'.json', '.jsonl', '.csv', '.html', '.txt', '.md'}
TEXT_MAX_BYTES = 200 * 2 ** 20        # larger files are data, not records
LEDGER_FOLDER = 'label_ledger'
# the stage column/key is rewritten only where stages are recorded
# (old names too: a dry run reads the folders before they are renamed)
STAGE_FOLDERS = {LEDGER_FOLDER, 'label_suspects', 'D_nuclear_segmentation',
                 'E_nuclear_classification', 'F_cell_segmentation',
                 NOTEBOOKS['D_nuclear_segmentation'], NOTEBOOKS['E_nuclear_classification'],
                 NOTEBOOKS['F_cell_segmentation']}

_NAME_RE = re.compile('|'.join(re.escape(n) for n in
                               sorted(NOTEBOOKS, key=len, reverse=True)))
_CODE_RE = re.compile(r'(?<![A-Za-z0-9])(' + '|'.join(re.escape(c) for c in CODES) + r')(?![A-Za-z0-9])')
_STAGE_KEY_RE = re.compile(r'("stage"\s*:\s*")([^"]*)(")')


def new_text(text: str) -> str:
    """*text* with the old notebook names and the hyphenated stage codes
    replaced (the single-letter stages need :func:`new_stages`)."""
    text = _NAME_RE.sub(lambda m: NOTEBOOKS[m.group(0)], text)
    return _CODE_RE.sub(lambda m: CODES[m.group(1)], text)


def new_name(name: str) -> str:
    """A file or folder name with old notebook names and stage codes replaced."""
    return new_text(name)


def new_stages(text: str, suffix: str) -> str:
    """The ``stage`` values of a JSON or CSV record mapped to the new codes."""
    if suffix == '.json':
        return _STAGE_KEY_RE.sub(
            lambda m: m.group(1) + STAGES.get(m.group(2), m.group(2)) + m.group(3), text)
    if suffix != '.csv':
        return text
    newline = '\r\n' if '\r\n' in text else '\n'
    rows = list(csv.reader(io.StringIO(text, newline='')))
    if not rows or 'stage' not in rows[0]:
        return text
    col = rows[0].index('stage')
    for row in rows[1:]:
        if col < len(row):
            row[col] = STAGES.get(row[col], row[col])
    out = io.StringIO(newline='')
    csv.writer(out, lineterminator=newline).writerows(rows)
    result = out.getvalue()
    if not text.endswith(('\n', '\r')):
        result = result[:-len(newline)]
    return result


class Migration:
    """The changes of one run; with *dry_run* they are only listed."""

    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self.lines = []
        self.conflicts = []

    def say(self, line: str) -> None:
        self.lines.append(line)
        print(line)

    # -- renames -------------------------------------------------------------
    def rename(self, path: Path, target: Path) -> Path:
        self.say(f'  rename  {path}  ->  {target.name}')
        if not self.dry_run:
            path.rename(target)
        return target

    def move_folder(self, old: Path, new: Path) -> None:
        """*old* renamed to *new*, or its files moved into an existing *new*."""
        if not new.exists():
            self.rename(old, new)
            return
        self.say(f'  merge   {old}  into  {new}')
        for item in sorted(old.iterdir()):
            target = new / item.name
            if target.exists():
                if item.is_dir() and target.is_dir():
                    self.move_folder(item, target)
                else:
                    self.conflicts.append(item)
                    self.say(f'  KEPT    {item}  ({target.name} exists in {new.name})')
                continue
            self.rename(item, target)
        if not self.dry_run and old.exists() and not any(old.iterdir()):
            old.rmdir()

    def rename_files(self, folder: Path) -> None:
        """Files and folders under *folder* named with old names or codes."""
        for path in sorted(folder.rglob('*'), key=lambda p: len(p.parts), reverse=True):
            name = new_name(path.name)
            if name != path.name:
                target = path.with_name(name)
                if target.exists():
                    self.conflicts.append(path)
                    self.say(f'  KEPT    {path}  ({name} exists)')
                else:
                    self.rename(path, target)

    # -- text ----------------------------------------------------------------
    def rewrite(self, path: Path, stages: bool) -> None:
        if path.suffix.lower() not in TEXT_SUFFIXES or not path.is_file():
            return
        if path.stat().st_size > TEXT_MAX_BYTES:
            return
        raw = path.read_bytes()
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            return
        new = new_text(text)
        if stages:
            new = new_stages(new, path.suffix.lower())
        if new != text:
            self.say(f'  rewrite {path}')
            if not self.dry_run:
                path.write_bytes(new.encode('utf-8'))

    def rewrite_tree(self, folder: Path) -> None:
        for path in sorted(folder.rglob('*')):
            parts = {folder.name, *path.relative_to(folder).parts[:-1]}
            stages = bool(STAGE_FOLDERS & parts)
            self.rewrite(path, stages)

    # -- the two kinds of place ----------------------------------------------
    def data_folder(self, folder: Path) -> None:
        folder = Path(folder)
        if not folder.is_dir():
            self.say(f'{folder}: not a folder -- skipped')
            return
        marker = folder / MARKER
        if marker.exists():
            self.say(f'{folder}: migrated already ({MARKER}) -- skipped')
            return
        self.say(f'{folder}:')
        start = len(self.lines)
        for old, new in NOTEBOOKS.items():
            if (folder / old).is_dir():
                self.move_folder(folder / old, folder / new)
        # with a dry run the folders keep their old names: read them there
        places = [folder / n for n in (*NOTEBOOKS.values(), *NOTEBOOKS, LEDGER_FOLDER)]
        for place in places:
            if place.is_dir():
                self.rename_files(place)
        for place in places:
            if place.is_dir():
                self.rewrite_tree(place)
        for path in sorted(folder.iterdir()):
            if path.is_file():
                self.rewrite(path, stages=False)
        if len(self.lines) == start:
            self.say('  nothing to change')
        self.finish(marker)

    def repo(self, root: Path) -> None:
        root = Path(root)
        marker = root / 'results' / MARKER
        if marker.exists():
            self.say(f'{root}: migrated already (results/{MARKER}) -- skipped')
            return
        self.say(f'{root} (repository):')
        start = len(self.lines)
        src = root / 'src'
        for path in sorted(src.glob('*.json')):
            target = path.with_name(new_name(path.name))
            if target != path:
                if target.exists():
                    self.conflicts.append(path)
                    self.say(f'  KEPT    {path}  ({target.name} exists)')
                    continue
                self.rename(path, target)
                if self.dry_run:
                    continue
                path = target
            self.rewrite(path, stages=False)
        for name in ('label_suspects', 'repair_training_crops', 'repair_model'):
            place = root / 'results' / name
            if place.is_dir():
                self.rename_files(place)
                self.rewrite_tree(place)
        if len(self.lines) == start:
            self.say('  nothing to change')
        self.finish(marker)

    def finish(self, marker: Path) -> None:
        if self.dry_run:
            return
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({
            'migrated': datetime.now().isoformat(timespec='seconds'),
            'notebooks': NOTEBOOKS, 'stages': STAGES,
            'kept': [str(p) for p in self.conflicts]}, indent=1), encoding='utf-8')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[1],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folders', nargs='*', type=Path, help='data folders')
    parser.add_argument('--repo', action='store_true',
                        help="this machine's repository: src/*.json and results/")
    parser.add_argument('--dry-run', action='store_true', help='only list the changes')
    args = parser.parse_args(argv)
    if not args.folders and not args.repo:
        parser.error('name a data folder, or --repo')
    run = Migration(dry_run=args.dry_run)
    if args.repo:
        run.repo(Path(__file__).resolve().parents[1])
    for folder in args.folders:
        run.data_folder(folder)
    if run.conflicts:
        print(f'\n{len(run.conflicts)} item(s) kept under the old name -- see KEPT above')
    return 1 if run.conflicts else 0


if __name__ == '__main__':
    sys.exit(main())
