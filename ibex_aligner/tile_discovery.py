from __future__ import annotations

"""
Tile Discovery and Matching for IBEX Registration
===================================================

Scans round folders containing individual IMS tile files and matches
corresponding tiles across rounds by their "Image N" suffix.

Typical naming: ``IBEX1_deconv_Image 3.ims``, ``IBEX2_deconv_Image 3.ims``
"""

import re
import logging
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_TILE_PATTERN = re.compile(r"Image\s*(\d+)", re.IGNORECASE)


@dataclass
class TileInfo:
    """Metadata for a single IMS tile file."""

    path: Path
    tile_index: int  # extracted from "Image N"
    round_name: str  # folder name or filename prefix


@dataclass
class TileMatch:
    """A matched pair of tiles across two rounds."""

    tile_index: int
    reference: TileInfo
    moving: TileInfo


def discover_tiles(folder: Path) -> list[TileInfo]:
    """
    Scan a folder for IMS tile files and extract tile indices.

    Parameters
    ----------
    folder : Path
        Directory containing ``*.ims`` files with "Image N" in the name.

    Returns
    -------
    list[TileInfo]
        Sorted by tile_index.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Tile folder not found: {folder}")

    ims_files = sorted(folder.glob("*.ims"))
    if not ims_files:
        raise FileNotFoundError(f"No .ims files found in {folder}")

    tiles: list[TileInfo] = []
    round_name = folder.name

    for path in ims_files:
        match = _TILE_PATTERN.search(path.stem)
        if match is None:
            logger.warning(f"Skipping {path.name}: no 'Image N' pattern found")
            continue
        tile_index = int(match.group(1))
        tiles.append(TileInfo(path=path, tile_index=tile_index, round_name=round_name))

    tiles.sort(key=lambda t: t.tile_index)

    # Warn on gaps
    if tiles:
        indices = [t.tile_index for t in tiles]
        expected = set(range(min(indices), max(indices) + 1))
        missing = expected - set(indices)
        if missing:
            logger.warning(
                f"Gap in tile indices for {round_name}: "
                f"missing {sorted(missing)}"
            )

    logger.info(
        f"Discovered {len(tiles)} tiles in {round_name}: "
        f"indices {[t.tile_index for t in tiles]}"
    )
    return tiles


def match_tiles(
    ref_tiles: list[TileInfo],
    mov_tiles: list[TileInfo],
) -> list[TileMatch]:
    """
    Inner-join tiles from two rounds on tile_index.

    Parameters
    ----------
    ref_tiles : list[TileInfo]
        Tiles from the reference round.
    mov_tiles : list[TileInfo]
        Tiles from the moving round.

    Returns
    -------
    list[TileMatch]
        Matched pairs, sorted by tile_index.
    """
    ref_map = {t.tile_index: t for t in ref_tiles}
    mov_map = {t.tile_index: t for t in mov_tiles}

    common = sorted(set(ref_map) & set(mov_map))
    ref_only = sorted(set(ref_map) - set(mov_map))
    mov_only = sorted(set(mov_map) - set(ref_map))

    if ref_only:
        logger.warning(
            f"Tiles only in reference ({ref_tiles[0].round_name}): {ref_only}"
        )
    if mov_only:
        logger.warning(
            f"Tiles only in moving ({mov_tiles[0].round_name}): {mov_only}"
        )

    matches = [
        TileMatch(
            tile_index=idx,
            reference=ref_map[idx],
            moving=mov_map[idx],
        )
        for idx in common
    ]

    logger.info(
        f"Matched {len(matches)} tile pairs "
        f"({ref_tiles[0].round_name} <-> {mov_tiles[0].round_name})"
    )
    return matches
