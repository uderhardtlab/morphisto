"""
scripts/build_landing.py
The MORPHISTO landing page: ``notebooks/morphisto/00_MORPHISTO.ipynb`` -- one
markdown cell, rendered as a web page in JupyterLab, with a card per pipeline
notebook (A-J) that opens it in a JupyterLab tab -- and its icons in
``notebooks/morphisto/landing/``.

Every icon is the MORPHISTO emblem's horned tile (dark-teal outline, teal
tissue, orange nuclei) with a picture of what its step does and the step
letter in the step's colour (``morphisto_widgets.STEP_COLORS``).

The page is a notebook, not an ``.html`` file: JupyterLab shows HTML files in
a sandboxed frame whose links cannot open notebooks, while links in a rendered
markdown cell open them in JupyterLab.

Usage: ``python scripts/build_landing.py`` (re-run after adding a notebook).
"""

from __future__ import annotations

import json
import shutil
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'notebooks' / 'morphisto'
# the one manual of the pipeline: written in docs/, rendered next to the page
# (JupyterLab serves notebooks/morphisto only); linked from the page alone
MANUAL_MD = ROOT / 'docs' / 'MORPHISTO_Manual.md'
MANUAL_HTML = 'MORPHISTO_Manual.html'
ASSETS = OUT_DIR / 'landing'
LOGO = ROOT / 'misc' / 'MORPHISTO_trans.png'
sys.path.insert(0, str(ROOT / 'src'))

import morphisto_widgets as mw  # noqa: E402

# the emblem's palette
DARK, TEAL, LIGHT, PALE = '#0b4d5b', '#3e9ea7', '#8fd0d0', '#d9f0f0'
ORANGE, ORANGE_LINE, WHITE = '#f7a541', '#c55a11', '#ffffff'

# (notebook, step, title, what it does, reads, writes)
NOTEBOOKS = {
    'IMAGE': [
        ('A_alignment', 'A', 'Alignment',
         'Rounds and tiles of an IBEX stack brought into register, channel by channel.',
         'IBEX rounds (.ims)', 'aligned stack'),
        ('B_spectral_unmixing', 'B', 'Spectral unmixing',
         'Bleed-through out: fluorophores separated from overlapping channels.',
         '.ims', 'unmixed OME-TIFF'),
        ('C_deconvolution', 'C', 'Deconvolution',
         'Out-of-focus light put back where it came from, with a measured or '
         'computed PSF.', '.ims / .tif', 'deconvolved .ims'),
        ('D_image_restoration', 'D', 'Image restoration',
         'Channel arithmetic, then denoise, flatten, sharpen: a recipe per channel, '
         'previewed, then streamed over the whole volume.', '.ims', 'restored .ims + report'),
    ],
    'OBJECTS': [
        ('E_nuclear_segmentation', 'E', 'Nuclear segmentation',
         'Every nucleus found with Cellpose, and the model trained on your '
         'repairs.', 'image', 'nuclei labels'),
        ('E+_repair_labels', 'E', 'Review & repair labels',
         'Refine, check, rank the suspects, repair by hand -- whole image or crops, '
         'desktop or iPad -- and export the labels to keep.', 'image + labels',
         'nuclei labels + crops'),
        ('F_nuclear_classification', 'F', 'Nuclear classification',
         'Click examples, train, predict: every nucleus positive or negative, '
         'with a blind test.', 'E labels + markers', 'classes + repaired nuclei'),
        ('G_cell_segmentation', 'G', 'Cell segmentation',
         'Whole cells grown from their nuclei, reviewed, with protrusion dots.',
         'F export + .ims', 'cell labels + features'),
    ],
    'ANALYSIS': [
        ('H_morphology_analysis_v2', 'H', 'Morphology v2',
         'Shape space, archetypes and each cell\'s tissue context.',
         'G export', 'archetypes + .h5ad'),
        ('I_cytometry_analysis', 'I', 'Cytometry',
         'FlowJo-style gating on every nucleus and cell; populations light up in '
         'the tissue.', 'F / G / H results', 'populations + gates'),
        ('J_comparative_analysis', 'J', 'Comparative analysis',
         'Reference against condition: a shape classifier and the statistics '
         'between samples.', 'H analysis', 'comparison tables'),
    ],
}
# where each notebook leads: the next step, then the alternatives (optional
# steps, branches); the last one leads back to the overview
NEXT = {
    # unmixing and deconvolution need the raw intensities: restoration after them
    'A_alignment': ('B_spectral_unmixing', ['C_deconvolution', 'D_image_restoration',
                                            'E_nuclear_segmentation']),
    'B_spectral_unmixing': ('C_deconvolution', ['D_image_restoration',
                                                'E_nuclear_segmentation']),
    'C_deconvolution': ('D_image_restoration', ['E_nuclear_segmentation']),
    'D_image_restoration': ('E_nuclear_segmentation', []),
    # refine, review and repair are E+ (2026-12-09): E's labels go there first
    'E_nuclear_segmentation': ('E+_repair_labels', ['F_nuclear_classification']),
    'E+_repair_labels': ('F_nuclear_classification', ['E_nuclear_segmentation']),
    'F_nuclear_classification': ('G_cell_segmentation', []),
    # H v1 is off the page for now (user, 2026-12-08): G leads to H v2
    'G_cell_segmentation': ('H_morphology_analysis_v2', ['I_cytometry_analysis']),
    'H_morphology_analysis': ('I_cytometry_analysis', ['J_comparative_analysis']),
    'H_morphology_analysis_v2': ('I_cytometry_analysis', ['J_comparative_analysis']),
    'I_cytometry_analysis': ('J_comparative_analysis', []),
    'J_comparative_analysis': (None, []),
}
# the letter shown for a notebook when it is not just its step's (badge, buttons)
LABELS = {'E+_repair_labels': 'E+'}
NEXT_MARK = '<!-- morphisto:next -->'
LANDING = '00_MORPHISTO'

# notebooks still being built: a banner on their card, a tag where they are linked
UNDER_CONSTRUCTION = {'B_spectral_unmixing', 'J_comparative_analysis'}
TAPE, TAPE_INK = '#ffd23f', '#1f1f1f'


def _tag(nb: str) -> str:
    """A small 'under construction' tag after a link to *nb* (or nothing)."""
    if nb not in UNDER_CONSTRUCTION:
        return ''
    return (f' <span style="display:inline-block;vertical-align:middle;background:{TAPE};'
            f'color:{TAPE_INK};border-radius:6px;padding:0 6px;font-size:10.5px;'
            f'font-weight:bold;letter-spacing:1px;font-family:sans-serif">'
            f'&#9888; UNDER CONSTRUCTION</span>')

STAGES = {'IMAGE': ('Prepare the image', 'A &#8211; D'),
          'OBJECTS': ('Find the objects', 'E &#8211; G'),
          'ANALYSIS': ('Read the biology', 'H &#8211; J')}


# ----------------------------------------------------------------------------
# Icons
# ----------------------------------------------------------------------------

def _nucleus(cx, cy, rx, ry, rot=0, fill=ORANGE, line=ORANGE_LINE, w=3):
    return (f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{fill}" stroke="{line}" '
            f'stroke-width="{w}" transform="rotate({rot} {cx} {cy})"/>')


def _cell(path, nucleus):
    return (f'<path d="{path}" fill="{LIGHT}" stroke="{DARK}" stroke-width="3"/>' + nucleus)


GLYPHS = {
    # two rounds out of register, a crosshair where they meet
    'A_alignment': (
        f'<rect x="26" y="44" width="44" height="34" rx="6" fill="{LIGHT}" stroke="{DARK}" stroke-width="3"/>'
        f'<rect x="46" y="58" width="44" height="34" rx="6" fill="none" stroke="{WHITE}" '
        f'stroke-width="3" stroke-dasharray="6 4"/>'
        f'<circle cx="64" cy="70" r="8" fill="none" stroke="{ORANGE}" stroke-width="4"/>'
        f'<path d="M64 56 V84 M50 70 H78" stroke="{ORANGE}" stroke-width="3" stroke-linecap="round"/>'),
    # noise on the left, a clean nucleus on the right, a sparkle
    'D_image_restoration': (
        ''.join(f'<circle cx="{x}" cy="{y}" r="2.2" fill="{WHITE}" opacity="{o}"/>'
                for x, y, o in [(28, 50, .9), (36, 62, .6), (26, 74, .8), (40, 84, .5),
                                (31, 92, .7), (45, 52, .5), (44, 70, .8), (22, 62, .5),
                                (36, 100, .6)])
        + _nucleus(74, 76, 18, 14, -20)
        + f'<path d="M48 44 L51 52 L59 55 L51 58 L48 66 L45 58 L37 55 L45 52 Z" fill="{WHITE}"/>'),
    # three overlapping emission spectra over a baseline
    'B_spectral_unmixing': (
        f'<path d="M22 98 H98" stroke="{DARK}" stroke-width="3" stroke-linecap="round"/>'
        f'<path d="M24 97 C38 97 36 52 46 52 C56 52 54 97 70 97" fill="none" stroke="{LIGHT}" '
        f'stroke-width="4" stroke-linecap="round"/>'
        f'<path d="M36 97 C50 97 50 44 61 44 C72 44 70 97 86 97" fill="none" stroke="{ORANGE}" '
        f'stroke-width="4" stroke-linecap="round"/>'
        f'<path d="M52 97 C66 97 66 60 76 60 C86 60 84 97 98 97" fill="none" stroke="{WHITE}" '
        f'stroke-width="4" stroke-linecap="round"/>'),
    # a blurred spot sharpened into a point
    'C_deconvolution': (
        f'<circle cx="38" cy="72" r="18" fill="{ORANGE}" opacity=".22"/>'
        f'<circle cx="38" cy="72" r="12" fill="{ORANGE}" opacity=".4"/>'
        f'<circle cx="38" cy="72" r="6" fill="{ORANGE}" opacity=".75"/>'
        f'<path d="M58 72 H74 M68 65 L75 72 L68 79" fill="none" stroke="{WHITE}" stroke-width="4" '
        f'stroke-linecap="round" stroke-linejoin="round"/>'
        + _nucleus(88, 72, 6, 6)),
    # nuclei with their segmentation outlines
    'E_nuclear_segmentation': (
        ''.join(_nucleus(x, y, rx, ry, r) + f'<ellipse cx="{x}" cy="{y}" rx="{rx + 6}" ry="{ry + 6}" '
                f'fill="none" stroke="{WHITE}" stroke-width="2.5" stroke-dasharray="5 3" '
                f'transform="rotate({r} {x} {y})"/>'
                for x, y, rx, ry, r in [(42, 58, 11, 8, 20), (76, 60, 9, 7, -15), (56, 88, 12, 8, 5)])),
    # a split nucleus held together by a plaster
    'E+_repair_labels': (
        _nucleus(60, 72, 26, 18, -10)
        + f'<path d="M48 56 L56 66 L50 74 L60 84 L56 92" fill="none" stroke="{DARK}" stroke-width="3" '
          f'stroke-linecap="round" stroke-linejoin="round"/>'
        + f'<g transform="rotate(-35 62 72)"><rect x="42" y="64" width="40" height="16" rx="8" '
          f'fill="{WHITE}" stroke="{DARK}" stroke-width="2.5"/>'
          f'<rect x="56" y="66" width="12" height="12" rx="2" fill="{PALE}"/>'
          + ''.join(f'<circle cx="{x}" cy="{y}" r="1.4" fill="{DARK}"/>'
                    for x, y in [(48, 69), (48, 75), (76, 69), (76, 75)]) + '</g>'),
    # positive and negative nuclei
    'F_nuclear_classification': (
        _nucleus(42, 56, 12, 9, 15) + _nucleus(80, 86, 12, 9, -10)
        + _nucleus(78, 54, 11, 8, -20, fill=PALE, line=DARK)
        + _nucleus(44, 88, 11, 8, 10, fill=PALE, line=DARK)
        + f'<path d="M42 50 V62 M36 56 H48" stroke="{WHITE}" stroke-width="3" stroke-linecap="round"/>'
        + f'<path d="M74 86 H86" stroke="{WHITE}" stroke-width="3" stroke-linecap="round"/>'
        + f'<path d="M72 54 H84" stroke="{DARK}" stroke-width="3" stroke-linecap="round"/>'
        + f'<path d="M38 88 H50" stroke="{DARK}" stroke-width="3" stroke-linecap="round"/>'),
    # whole cells around their nuclei, as in the emblem
    'G_cell_segmentation': (
        _cell('M24 50 C24 40 34 36 44 38 C56 40 60 48 58 60 C56 72 46 76 36 74 C26 72 24 62 24 50 Z',
              _nucleus(42, 56, 7, 6))
        + _cell('M62 42 C72 36 92 40 94 54 C96 66 86 74 74 72 C64 70 58 54 62 42 Z',
                _nucleus(78, 56, 7, 6))
        + _cell('M36 82 C44 74 70 74 76 84 C82 96 68 104 54 102 C40 100 30 92 36 82 Z',
                _nucleus(56, 89, 7, 6))),
    # one cell as a 3D wireframe with a ruler
    'H_morphology_analysis': (
        f'<ellipse cx="58" cy="68" rx="28" ry="22" fill="{LIGHT}" stroke="{DARK}" stroke-width="3"/>'
        f'<ellipse cx="58" cy="68" rx="28" ry="8" fill="none" stroke="{WHITE}" stroke-width="2"/>'
        f'<ellipse cx="58" cy="68" rx="10" ry="22" fill="none" stroke="{WHITE}" stroke-width="2"/>'
        + _nucleus(64, 64, 8, 6, -15)
        + f'<path d="M30 100 H88" stroke="{WHITE}" stroke-width="3" stroke-linecap="round"/>'
        + ''.join(f'<path d="M{x} 100 V{95 if i % 2 else 92}" stroke="{WHITE}" stroke-width="2.5"/>'
                  for i, x in enumerate(range(30, 92, 10)))),
    # the archetype triangle: cell shapes at its corners, cells inside
    'H_morphology_analysis_v2': (
        f'<path d="M56 42 L84 88 L28 88 Z" fill="none" stroke="{WHITE}" stroke-width="3" '
        f'stroke-linejoin="round"/>'
        + ''.join(f'<circle cx="{x}" cy="{y}" r="3" fill="{LIGHT}" stroke="{DARK}" stroke-width="1.5"/>'
                  for x, y in [(55, 64), (62, 74), (47, 77), (56, 81), (66, 82), (51, 70)])
        + _nucleus(56, 42, 9, 6, 0) + _nucleus(84, 88, 6, 9, 30) + _nucleus(28, 88, 9, 9, 0)),
    # a dot plot with a gate
    'I_cytometry_analysis': (
        f'<path d="M28 42 V98 H94" fill="none" stroke="{DARK}" stroke-width="3" stroke-linecap="round" '
        f'stroke-linejoin="round"/>'
        + ''.join(f'<circle cx="{x}" cy="{y}" r="2.6" fill="{c}"/>'
                  for x, y, c in [(40, 88, LIGHT), (46, 84, LIGHT), (38, 80, LIGHT), (50, 90, LIGHT),
                                  (44, 76, LIGHT), (70, 58, ORANGE), (76, 54, ORANGE),
                                  (72, 64, ORANGE), (80, 60, ORANGE), (66, 52, ORANGE),
                                  (78, 68, ORANGE), (56, 70, WHITE), (86, 84, WHITE)])
        + f'<path d="M60 48 L84 44 L90 66 L70 74 Z" fill="none" stroke="{WHITE}" stroke-width="2.5" '
          f'stroke-dasharray="5 3" stroke-linejoin="round"/>'),
    # two conditions side by side
    'J_comparative_analysis': (
        f'<path d="M24 98 H96" stroke="{DARK}" stroke-width="3" stroke-linecap="round"/>'
        + ''.join(f'<rect x="{x}" y="{98 - h}" width="10" height="{h}" rx="2" fill="{c}" '
                  f'stroke="{DARK}" stroke-width="2"/>'
                  for x, h, c in [(28, 38, LIGHT), (40, 24, ORANGE), (56, 22, LIGHT),
                                  (68, 44, ORANGE), (84, 30, LIGHT)])
        + f'<path d="M84 50 H94 M84 58 H94 M92 44 L86 64" stroke="{WHITE}" stroke-width="2.5" '
          f'stroke-linecap="round"/>'),
}


def icon_svg(notebook: str, step: str) -> str:
    """The horned tile with the step's picture and its letter."""
    color = mw.STEP_COLORS[step]
    text = mw._text_on(color)
    horns = (f'<path d="M22 40 C10 28 12 10 28 4 C22 16 24 28 36 36 Z" fill="{DARK}"/>'
             f'<path d="M98 40 C110 28 108 10 92 4 C98 16 96 28 84 36 Z" fill="{DARK}"/>')
    tile = (f'<rect x="10" y="28" width="100" height="84" rx="20" fill="{TEAL}" stroke="{DARK}" '
            f'stroke-width="6"/>')
    label = LABELS.get(notebook, step)
    size, y = (16, 111.5) if len(label) == 1 else (13, 110.5)
    badge = (f'<circle cx="104" cy="106" r="14" fill="{color}" stroke="{WHITE}" stroke-width="3"/>'
             f'<text x="104" y="{y}" text-anchor="middle" font-family="Georgia, serif" '
             f'font-size="{size}" font-weight="bold" fill="{text}">{label}</text>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 122 122" width="122" '
            f'height="122">{horns}{tile}<g>{GLYPHS[notebook]}</g>{badge}</svg>\n')


LIBRARY_ICON = 'MORPHISTO_library.svg'


def library_svg() -> str:
    """The horned tile with a shelf of books in the steps' colours: the icon of
    the button back to the landing page (the library of all notebooks)."""
    horns = (f'<path d="M22 40 C10 28 12 10 28 4 C22 16 24 28 36 36 Z" fill="{DARK}"/>'
             f'<path d="M98 40 C110 28 108 10 92 4 C98 16 96 28 84 36 Z" fill="{DARK}"/>')
    tile = (f'<rect x="10" y="28" width="100" height="84" rx="20" fill="{TEAL}" stroke="{DARK}" '
            f'stroke-width="6"/>')
    colors = [mw.STEP_COLORS[k] for k in 'ACEGHJ']
    books = ''.join(
        f'<rect x="{x}" y="{94 - h}" width="11" height="{h}" rx="2" fill="{c}" '
        f'stroke="{DARK}" stroke-width="2.5"/>'
        for x, h, c in zip((26, 38, 50, 62, 74), (40, 46, 36, 44, 38), colors))
    leaning = (f'<rect x="86" y="54" width="11" height="40" rx="2" fill="{colors[5]}" '
               f'stroke="{DARK}" stroke-width="2.5" transform="rotate(14 92 94)"/>')
    shelf = (f'<path d="M20 96 H100" stroke="{DARK}" stroke-width="5" stroke-linecap="round"/>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 122 122" width="122" '
            f'height="122">{horns}{tile}<g>{books}{leaning}{shelf}</g></svg>\n')


# ----------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------

def _card(notebook, step, title, what, reads, writes) -> str:
    color = mw.STEP_COLORS[step]
    band = ''
    if notebook in UNDER_CONSTRUCTION:            # construction tape across the top
        band = (f'<div style="margin:-14px -14px 8px -14px;padding:5px 0;background:{TAPE};'
                f'color:{TAPE_INK};border-radius:16px 16px 0 0;border-bottom:3px dashed {TAPE_INK};'
                f'font-family:sans-serif;font-size:11.5px;font-weight:bold;letter-spacing:2px">'
                f'&#9888; UNDER CONSTRUCTION</div>')
    return (
        f'<a href="{notebook}.ipynb" title="Open {notebook}" style="display:inline-block;'
        f'vertical-align:top;width:208px;margin:8px;padding:14px 14px 12px 14px;'
        f'border-radius:18px;background:{WHITE};border:2px solid {color};'
        f'box-shadow:0 3px 10px #c9dcde;text-decoration:none;color:#17323a;text-align:center">'
        f'{band}'
        f'<img src="landing/{notebook}.svg" width="112" height="112" alt="{title}">'
        f'<div style="font-family:Georgia, serif;font-size:19px;font-weight:bold;color:{DARK};'
        f'margin:4px 0 6px 0;line-height:1.15">{title}</div>'
        f'<div style="font-size:12.5px;line-height:1.4;color:#33525a;min-height:70px">{what}</div>'
        f'<div style="margin-top:10px;padding-top:8px;border-top:2px solid {color};'
        f'font-size:11.5px;color:#5c7a80">{reads} <b style="color:{ORANGE_LINE}">&#8594;</b> '
        f'{writes}</div></a>')


def page() -> str:
    pills = ' '.join(
        f'<span style="display:inline-block;background:{c};color:{mw._text_on(c)};'
        f'border-radius:12px;padding:2px 10px;margin:2px;font-weight:bold;font-size:13px">{s}</span>'
        for s, c in mw.STEP_COLORS.items())
    parts = [
        f'<div style="text-align:center;padding:22px 10px 10px 10px;background:{WHITE};'
        f'border-radius:20px;border:3px solid {DARK};box-shadow:0 4px 14px #c9dcde">'
        f'<img src="landing/MORPHISTO.png" width="560" alt="MORPHISTO -- Morphologies In Situ '
        f'Ontology">'
        f'<div style="font-family:Georgia, serif;font-size:20px;color:{DARK};margin:10px 0 6px 0">'
        f'From the raw volume to every cell&#8217;s shape, class and place in the tissue.</div>'
        f'<div style="margin:8px 0 6px 0">{pills}</div>'
        f'<div style="font-size:12.5px;color:#5c7a80;margin:6px 0 4px 0">Pick a step below -- it '
        f'opens in a new tab. Every notebook takes the previous step&#8217;s newest results from '
        f'the data folder, writes its own <code>&lt;data folder&gt;/&lt;notebook&gt;/</code>, '
        f'asks before replacing a file and keeps a run record.</div>'
        f'<a href="landing/{MANUAL_HTML}" title="Open the manual" style="display:inline-block;'
        f'margin:8px 0 4px 0;padding:6px 18px;border-radius:12px;background:{DARK};color:{WHITE};'
        f'font-family:Georgia, serif;font-size:15px;font-weight:bold;text-decoration:none;'
        f'box-shadow:0 2px 6px #b5c9cc">&#9776;&#160; Manual</a></div>',
    ]
    for stage, cards in NOTEBOOKS.items():
        name, steps = STAGES[stage]
        parts.append(
            f'<div style="margin:26px 0 4px 8px;font-family:Georgia, serif;font-size:22px;'
            f'font-weight:bold;color:{DARK}">'
            f'<span style="color:{ORANGE_LINE}">&#9679;</span> {name} '
            f'<span style="font-size:14px;font-weight:normal;color:#5c7a80">&#160;{steps}</span>'
            f'</div>')
        parts.append('<div>' + ''.join(_card(*c) for c in cards) + '</div>')
    parts.append(
        f'<div style="margin:26px 8px 6px 8px;padding-top:10px;border-top:2px solid {PALE};'
        f'font-size:12px;color:#5c7a80">Lock a notebook with the button next to its pipeline bar '
        f'so no save can overwrite it. The environment is <code>danuser</code>; the X_ tools live '
        f'one folder up, in <code>notebooks/</code>.</div>')
    return ''.join(parts)


def _info(nb: str):
    """(step, title) of a pipeline notebook."""
    for cards in NOTEBOOKS.values():
        for name, step, title, *_ in cards:
            if name == nb:
                return step, title
    raise KeyError(nb)


def _pill(nb: str) -> str:
    """A small labelled button to notebook *nb*: its icon, letter and title
    in its step's colour (the alternatives of the next-notebook cell)."""
    step, title = _info(nb)
    color = mw.STEP_COLORS[step]
    return (f'<a href="{nb}.ipynb" style="{PILL};background:{color};color:{mw._text_on(color)}">'
            f'<img src="landing/{nb}.svg" width="30" height="30" style="vertical-align:middle;'
            f'margin-right:6px">{LABELS.get(nb, step)} &#183; {title}</a>{_tag(nb)}')


def _overview_pill() -> str:
    """The small labelled button back to the landing page (the library of all
    notebooks), the size of the alternatives' buttons. Square icons only: the
    notebook's CSS (img {height: auto}) ignores the height of an image."""
    return (f'<a href="{LANDING}.ipynb" style="{PILL};background:{DARK};color:{WHITE}">'
            f'<img src="landing/{LIBRARY_ICON}" width="30" height="30" style="vertical-align:middle;'
            f'margin-right:6px">MORPHISTO library</a>')


PILL = ('display:inline-block;vertical-align:middle;padding:4px 14px 4px 6px;margin:0 8px 6px 0;'
        'border-radius:11px;font-family:Georgia, serif;font-size:14px;font-weight:bold;'
        'text-decoration:none;box-shadow:0 1px 4px #b5c9cc')


def next_cell(nb: str) -> str:
    """The last cell of notebook *nb*: a button to the next notebook (its
    icon, in its step's colour), below it smaller labelled buttons to the
    alternatives and to the overview."""
    nxt, others = NEXT[nb]
    small = 'font-size:13px;color:#5c7a80'
    button = ('display:inline-block;vertical-align:middle;padding:8px 20px 8px 10px;'
              'border-radius:14px;font-family:Georgia, serif;font-size:18px;font-weight:bold;'
              'text-decoration:none;box-shadow:0 2px 6px #b5c9cc')
    if nxt is None:
        color, text = DARK, WHITE
        link = (f'<a href="{LANDING}.ipynb" style="{button};background:{color};color:{text}">'
                f'<img src="landing/{LIBRARY_ICON}" width="52" height="52" '
                f'style="vertical-align:middle;margin-right:10px">'
                f'Back to the MORPHISTO library &#8594;</a>')
        lead = 'The end of the pipeline. Export, end the kernel above, then start the next sample:'
        tail = ''
    else:
        step, title = _info(nxt)
        color = mw.STEP_COLORS[step]
        text = mw._text_on(color)
        link = (f'<a href="{nxt}.ipynb" style="{button};background:{color};color:{text}">'
                f'<img src="landing/{nxt}.svg" width="52" height="52" style="vertical-align:middle;'
                f'margin-right:10px">Next: {LABELS.get(nxt, step)} &#183; {title} &#8594;</a>'
                f'{_tag(nxt)}')
        lead = 'Done here? Export, end the kernel above, then move on:'
        alts = ''.join(_pill(o) for o in others)
        tail = (f'<div style="margin-top:12px"><span style="{small};vertical-align:middle;'
                f'margin-right:8px">{"or" if others else "or see"}</span>'
                f'{alts}{_overview_pill()}</div>')
    return (f'{NEXT_MARK}\n'
            f'<div style="margin:18px 0 8px 0;padding:14px 18px;border-radius:16px;'
            f'border:2px solid {color};background:{WHITE};box-shadow:0 3px 10px #c9dcde">'
            f'<div style="{small};margin-bottom:10px">{lead}</div>{link}{tail}</div>')


def add_next_buttons(out_dir: Path = OUT_DIR) -> list:
    """Put (or renew) the next-notebook cell at the end of every pipeline
    notebook (edited byte-exact with scripts/nbio.py)."""
    sys.path.insert(0, str(ROOT / 'scripts'))
    import nbio

    done = []
    for nb in NEXT:
        path = out_dir / f'{nb}.ipynb'
        if not path.is_file():
            continue
        book = nbio.load(path)
        text = next_cell(nb)
        found = [i for i in range(len(book.cells)) if book.source(i).startswith(NEXT_MARK)]
        if found:
            if book.source(found[0]) == text:
                continue
            book.set_source(found[0], text)
        else:
            cell = nbio.md(text)
            if book.data.get('nbformat_minor', 5) < 5:      # nbformat 4.4: cells have no id
                cell.pop('id', None)
            book.cells.append(cell)
        book.save()
        done.append(nb)
    return done


def notebook(text: str) -> dict:
    return {
        'cells': [{'cell_type': 'markdown', 'id': uuid.uuid4().hex[:16], 'metadata': {},
                   'source': [text]}],
        # what the danuser kernel reports: JupyterLab finds nothing to update
        # (the page never shows as modified)
        'metadata': {'kernelspec': {'display_name': 'Python 3 (ipykernel)', 'language': 'python',
                                    'name': 'python3'},
                     'language_info': {'codemirror_mode': {'name': 'ipython', 'version': 3},
                                       'file_extension': '.py', 'mimetype': 'text/x-python',
                                       'name': 'python', 'nbconvert_exporter': 'python',
                                       'pygments_lexer': 'ipython3', 'version': '3.9.25'}},
        'nbformat': 4, 'nbformat_minor': 5}


MANUAL_STYLE = f'''
body {{ font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; max-width: 920px;
       margin: 32px auto; padding: 0 22px; line-height: 1.6; color: #17323a; }}
h1, h2, h3, h4 {{ font-family: Georgia, serif; color: {DARK}; }}
h1 {{ font-size: 2em; border-bottom: 3px solid {TEAL}; padding-bottom: .25em; }}
h2 {{ font-size: 1.55em; margin-top: 2.2em; border-bottom: 2px solid {PALE}; padding-bottom: .2em; }}
h3 {{ font-size: 1.2em; margin-top: 1.6em; }}
a {{ color: {TEAL}; }}
code {{ background: #eef6f6; padding: 1px 5px; border-radius: 4px; font-size: .92em; }}
pre {{ background: #f4f9f9; padding: 12px 14px; border-radius: 8px; overflow-x: auto; }}
pre code {{ background: none; padding: 0; }}
table {{ border-collapse: collapse; margin: 12px 0; font-size: .94em; }}
th, td {{ border: 1px solid #cfe3e3; padding: 5px 10px; text-align: left; vertical-align: top; }}
th {{ background: {PALE}; }}
blockquote {{ border-left: 4px solid {ORANGE}; margin: 12px 0; padding: 4px 14px;
             background: #fff7ec; }}
'''


def manual_html(text: str) -> str:
    """The manual (Markdown) as a standalone HTML page in the page's colours."""
    import markdown

    body = markdown.markdown(text, extensions=['tables', 'toc', 'fenced_code', 'sane_lists',
                                               'attr_list'])
    return ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<title>MORPHISTO manual</title>\n'
            f'<style>{MANUAL_STYLE}</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n')


def build(out_dir: Path = OUT_DIR) -> Path:
    assets = out_dir / 'landing'
    assets.mkdir(parents=True, exist_ok=True)
    icons = set()
    for cards in NOTEBOOKS.values():
        for nb, step, *_ in cards:
            (assets / f'{nb}.svg').write_text(icon_svg(nb, step), encoding='utf-8')
            icons.add(f'{nb}.svg')
    (assets / LIBRARY_ICON).write_text(library_svg(), encoding='utf-8')
    icons.add(LIBRARY_ICON)
    for old in assets.glob('*.svg'):            # icons of notebooks renamed or gone
        if old.name not in icons:
            old.unlink()
    shutil.copyfile(LOGO, assets / 'MORPHISTO.png')
    if MANUAL_MD.is_file():
        (assets / MANUAL_HTML).write_text(manual_html(MANUAL_MD.read_text(encoding='utf-8')),
                                          encoding='utf-8')
    path = out_dir / '00_MORPHISTO.ipynb'
    path.write_text(json.dumps(notebook(page()), indent=1, ensure_ascii=False) + '\n',
                    encoding='utf-8')
    return path


if __name__ == '__main__':
    missing = [nb for cards in NOTEBOOKS.values() for nb, *_ in cards
               if not (OUT_DIR / f'{nb}.ipynb').is_file()]
    if missing:
        print('note: no notebook for', ', '.join(missing))
    print('written', build())
    print('next-notebook buttons updated in:', ', '.join(add_next_buttons()) or 'none (current)')
