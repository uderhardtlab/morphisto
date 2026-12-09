"""
tests/test_morphology_widgets_v2.py
The widgets of notebook H v2 (src/morphology_widgets_v2.py): the group view
every later step uses can be the archetype specialists; the autoencoder's
loss and a 128-d latent can be chosen.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from morphology_widgets_v2 import MorphologyWidgets  # noqa: E402


def test_the_archetype_view_is_offered_and_read_back():
    controller = MorphologyWidgets()
    view = controller.widgets["cluster_view"]
    archetypes = [o for o in view.options if o.startswith("Archetype")]
    assert len(archetypes) == 1
    view.value = archetypes[0]
    assert controller.get_cluster_view() == "archetypes"
    view.value = "AE only"
    assert controller.get_cluster_view() == "ae"


def test_the_process_features_can_be_computed_and_chosen_for_the_embedding():
    controller = MorphologyWidgets()
    for chosen in (True, False):
        controller.widgets["compute_process"].value = chosen
        controller.widgets["use_process_features"].value = chosen
        assert controller.get_morphometric_params()["compute_process"] is chosen
        assert controller.get_shape_groups()["use_process"] is chosen


def test_the_autoencoder_loss_and_a_128_d_latent_can_be_chosen():
    controller = MorphologyWidgets()
    controller.widgets["latent_dim"].value = 128
    for loss in ("bce", "bce+dice"):
        controller.widgets["ae_loss"].value = loss
        params = controller.get_autoencoder_params()
        assert params["loss"] == loss and params["latent_dim"] == 128
