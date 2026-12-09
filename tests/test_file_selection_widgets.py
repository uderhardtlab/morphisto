"""
tests/test_file_selection_widgets.py
File selection of notebook E (src/widgets.py): the selected file and the
original a crop was cut from each have their own nuclei channel, named beside
the input from the .ims metadata; the original's channel is used for .ims
originals only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import create_default_config  # noqa: E402
from ims_writer import write_ims  # noqa: E402
from preprocessing import get_imaris_metadata  # noqa: E402
from widgets import SegmentationWidgets  # noqa: E402


def _ims(path: Path, names) -> str:
    vol = np.zeros((len(names), 4, 16, 16), np.uint16)
    write_ims(path, vol, voxel_um=(2.0, 0.5, 0.5), channel_names=names,
              build_pyramid=False)
    return str(path)


@pytest.fixture
def controller():
    return SegmentationWidgets(create_default_config())


def test_ims_metadata_names_the_channels(tmp_path):
    path = _ims(tmp_path / "a.ims", ["CD34", "Hoechst"])
    assert get_imaris_metadata(path)["channel_names"] == ["CD34", "Hoechst"]


def test_crop_and_original_have_their_own_nuclei_channel(controller, tmp_path):
    w = controller.widgets
    w["imaris_path"].value = _ims(tmp_path / "crop.ims", ["Hoechst"])
    w["nuclei_channel"].value = 0
    w["original_path"].value = _ims(tmp_path / "whole.ims", ["CD34", "CD206", "Hoechst"])
    w["original_channel"].value = 2
    files = controller.get_file_paths()
    assert files["nuclei_channel"] == 0 and files["original_channel"] == 2
    assert not w["original_channel"].disabled
    assert "Hoechst" in w["nuclei_channel_hint"].value
    assert "Hoechst" in w["original_channel_hint"].value
    assert "3 channels" in w["original_channel_hint"].value
    w["original_channel"].value = 5                     # beyond the file's channels
    assert "has 3 channels" in w["original_channel_hint"].value


def test_original_channel_only_for_ims_originals(controller, tmp_path):
    w = controller.widgets
    w["original_channel"].value = 2
    w["original_path"].value = str(tmp_path / "whole.tif")
    assert controller.get_file_paths()["original_channel"] == 0   # tif: one channel
    assert w["original_channel"].disabled
    assert "not used" in w["original_channel_hint"].value
    w["original_path"].value = ""
    files = controller.get_file_paths()
    assert files["original_path"] == "" and files["original_channel"] == 0
    assert w["original_channel"].disabled and w["original_channel_hint"].value == ""

def test_image_row_sets_the_file_and_its_voxel_size(controller, tmp_path):
    """LOAD DATA's image row (Browse): an .ims sets the Imaris path and the voxel
    size, any other file the TIFF path; a new image clears the original."""
    w = controller.widgets
    w["original_path"].value = str(tmp_path / "whole.tif")
    w["image_path"].value = _ims(tmp_path / "crop.ims", ["Hoechst"])
    files = controller.get_file_paths()
    assert files["mode"] == "imaris" and files["imaris_path"] == w["image_path"].value
    assert files["original_path"] == ""                 # belonged to the old image
    assert controller.get_voxel_resolution() == pytest.approx((2.0, 0.5, 0.5))
    w["image_path"].value = str(tmp_path / "nuclei.tif")
    files = controller.get_file_paths()
    assert files["mode"] == "tiff" and files["nuclei_path"] == str(tmp_path / "nuclei.tif")


def test_inputs_are_remembered_image_first(controller, tmp_path, monkeypatch):
    """The fields LOAD DATA shows and remembers: the image before its original,
    so filling them in (morphisto_io.Remembered) restores both."""
    import morphisto_io as mio
    import morphisto_widgets as mw

    monkeypatch.setattr(mw, "_DEFAULTS_DIR", tmp_path)
    fields = controller.display_single_file_controls()
    assert list(fields)[0] == "image" and "original" in fields
    crop = _ims(tmp_path / "crop.ims", ["Hoechst"])
    whole = _ims(tmp_path / "whole.ims", ["CD34", "Hoechst"])
    fields["image"].value = crop
    fields["original"].value = whole
    fields["original_channel"].value = 1
    mio.Remembered("E_test", fields).save()
    fresh = SegmentationWidgets(create_default_config())
    mio.Remembered("E_test", fresh.display_single_file_controls()).fill()
    files = fresh.get_file_paths()
    assert files["imaris_path"] == crop and files["original_path"] == whole
    assert files["original_channel"] == 1
