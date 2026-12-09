"""
ipad_repair/deploy.py
Publish the app to GitHub Pages: build it, copy the app files into a clone of
the pages repository, stamp the version (refreshes the iPad's offline cache),
commit and push.

    python ipad_repair/deploy.py --repo D:/claude/nuclei-repair-pages [--no-push]
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

APP = Path(__file__).resolve().parent
FILES = ['index.html', 'style.css', 'app.js', 'engine.js', 'store.js', 'config.js', 'sw.js',
         'manifest.webmanifest', 'README.md', 'icons', 'py/label_repair.py',
         'py/repair_core.py', 'vendor']


def stage(repo: Path) -> str:
    """Copy the app into *repo*; returns the stamped version."""
    for old in repo.iterdir():                 # the clone holds the app only
        if old.name == '.git':
            continue
        shutil.rmtree(old) if old.is_dir() else old.unlink()
    for name in FILES:
        src, dst = APP / name, repo / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copyfile(src, dst)
    (repo / '.nojekyll').write_text('')
    version = datetime.now().strftime('%Y.%m.%d-%H%M')
    config = repo / 'config.js'
    config.write_text(re.sub(r"version: '[^']*'", f"version: '{version}'",
                             config.read_text(encoding='utf-8')), encoding='utf-8')
    return version


def main() -> None:
    ap = argparse.ArgumentParser(description='Publish the iPad app to GitHub Pages')
    ap.add_argument('--repo', required=True, help='clone of the pages repository')
    ap.add_argument('--no-push', action='store_true')
    args = ap.parse_args()
    repo = Path(args.repo)
    if not (repo / '.git').is_dir():
        sys.exit(f'{repo} is not a git clone -- create the repository on GitHub and clone it')
    sys.path.insert(0, str(APP))
    import build
    build.build()
    version = stage(repo)
    git = ['git', '-C', str(repo)]
    if subprocess.run(git + ['rev-parse', '--verify', '-q', 'HEAD'],
                      capture_output=True).returncode:      # fresh clone of an empty repo
        subprocess.run(git + ['symbolic-ref', 'HEAD', 'refs/heads/main'], check=True)
    subprocess.run(git + ['add', '-A'], check=True)
    if subprocess.run(git + ['diff', '--cached', '--quiet']).returncode == 0:
        print('nothing changed')
        return
    subprocess.run(git + ['commit', '-m', f'Nuclei Repair {version}'], check=True)
    if not args.no_push:
        subprocess.run(git + ['push', '-u', 'origin', 'HEAD'], check=True)
    print(f'deployed {version}')


if __name__ == '__main__':
    main()
