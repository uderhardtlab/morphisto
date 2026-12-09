"""
ipad_repair/build.py
Make the app folder complete and deployable: copy the workstation's repair
code (src/label_repair.py -- the one source of truth) into py/, fetch the
tifffile wheel into vendor/, and draw the app icons.

    python ipad_repair/build.py
"""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

APP = Path(__file__).resolve().parent
SRC = APP.parent / 'src'
TIFFFILE = ('https://files.pythonhosted.org/packages/05/bf/'
            '04f3e61cb20a03678ca43f29bae9a7d0b7d9f563b86f5f600b2d8fba9712/'
            'tifffile-2026.9.20-py3-none-any.whl')


def sync_repair_code() -> Path:
    dst = APP / 'py' / 'label_repair.py'
    shutil.copyfile(SRC / 'label_repair.py', dst)
    return dst


def fetch_tifffile() -> Path:
    dst = APP / 'vendor' / TIFFFILE.rsplit('/', 1)[1]
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(TIFFFILE, timeout=60) as r:
            dst.write_bytes(r.read())
    return dst


def draw_icons() -> None:
    """Dark tile with three outlined nuclei, one split by a cut."""
    from PIL import Image, ImageDraw

    out = APP / 'icons'
    out.mkdir(exist_ok=True)
    for size, name in ((512, 'icon-512.png'), (192, 'icon-192.png'),
                       (180, 'apple-touch-icon.png')):
        k = size / 512
        im = Image.new('RGB', (size, size), (20, 23, 28))
        d = ImageDraw.Draw(im)
        for (cx, cy, r, color) in ((190, 210, 105, (76, 152, 230)),
                                   (330, 300, 90, (230, 150, 60)),
                                   (215, 375, 60, (90, 200, 130))):
            box = [(cx - r) * k, (cy - r) * k, (cx + r) * k, (cy + r) * k]
            d.ellipse(box, fill=tuple(int(c * 0.45) for c in color), outline=color,
                      width=max(2, int(14 * k)))
        d.line([70 * k, 240 * k, 310 * k, 175 * k], fill=(255, 211, 77), width=max(2, int(16 * k)))
        im.save(out / name)


def build() -> None:
    print('repair code ->', sync_repair_code().relative_to(APP))
    print('tifffile    ->', fetch_tifffile().relative_to(APP))
    if not (APP / 'icons' / 'icon-512.png').exists():
        draw_icons()
        print('icons       -> icons/')


if __name__ == '__main__':
    build()
