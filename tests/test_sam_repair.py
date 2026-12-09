"""SamRepair: clicks to SAM2 requests, results to labels, reruns and undo."""

import sys
from pathlib import Path

import numpy as np
import pytest

_root = Path(__file__).resolve().parent.parent
for _p in (str(_root / "src"), str(_root)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sam_repair as sr  # noqa: E402
from sam_bridge import SamWorkerError  # noqa: E402
from tests.sam_fakes import DeferredRunner, FakeClient, box_answer  # noqa: E402

# 25 slices of 10 um: label Z margin 2 slices, background Z margin 3 slices.
# 300 x 64 px: windows are 256 px high (start can be > 0) and the full 64 px wide.
SHAPE = (25, 300, 64)
VOX = (10.0, 0.5, 0.5)
BOUNDS = (0.0, 1000.0)
L, M = 1, 2
# L: squares centred on (y=250, x=20), half side per slice; widest z=11, then z=12.
HALVES = {9: 2, 10: 4, 11: 7, 12: 5, 13: 3}
IMAGE = np.random.default_rng(0).random(SHAPE).astype(np.float32)

BG = (5, 100, 40)  # background click; window (2:9, 0:256, 0:64)
W_BG = (slice(2, 9), slice(0, 256), slice(0, 64))
NEG1 = (5, 100, 50)  # inside W_BG
NEG2 = (6, 120, 30)  # inside W_BG
FAR = (20, 100, 40)  # outside W_BG (z)
ON_L = (11, 250, 20)  # in L; window (7:16, 44:300, 0:64)
W_L = (slice(7, 16), slice(44, 300), slice(0, 64))
CLICKS_IN_L_AND_M = [[11, 250, 20], [11, 250, 35]]
SPLIT_A, SPLIT_B = (11, 250, 14), (12, 250, 24)  # both in L; window W_L


def make_labels():
    labels = np.zeros(SHAPE, np.uint16)
    for z, h in HALVES.items():
        labels[z, 250 - h : 250 + h, 20 - h : 20 + h] = L
    labels[9:14, 244:256, 30:44] = M
    return labels


def box(center, half=2, shape=SHAPE):
    out = np.zeros(shape, bool)
    out[tuple(slice(max(c - half, 0), c + half + 1) for c in center)] = True
    return out


def empty_answer(call):
    shape = call["window"].shape
    return {int(o["id"]): np.zeros(shape, bool) for o in call["objects"]}, True, 0.01


def sequence(*answers):
    """respond() that answers the n-th call with answers[n] (a function of the call)."""
    state = {"n": 0}

    def respond(call):
        answer = answers[min(state["n"], len(answers) - 1)]
        state["n"] += 1
        return answer(call)

    return respond


def raise_error(call):
    raise SamWorkerError("SAM2 worker timed out after 120 s")


class Log:
    def __init__(self):
        self.applied = []
        self.failed = []

    def ok(self, labels, info, msg):
        self.applied.append((info, msg))

    def fail(self, msg):
        self.failed.append(msg)


@pytest.fixture(autouse=True)
def reset_settings():
    sr.SETTINGS.clear()
    sr.SETTINGS.update(model="hvit_b_cells", take_neighbours=False)
    yield
    sr.SETTINGS.clear()
    sr.SETTINGS.update(model="hvit_b_cells", take_neighbours=False)


@pytest.fixture
def labels():
    return make_labels()


@pytest.fixture
def client():
    return FakeClient()


@pytest.fixture
def repair(client):
    return sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client)


@pytest.fixture
def log():
    return Log()


def in_window(point, window):
    return [int(p - s.start) for p, s in zip(point, window)]


# --- module values and helpers ---------------------------------------------------


def test_models_and_settings_defaults():
    assert sr.MODELS == ("hvit_t_cells", "hvit_s_cells", "hvit_b_cells", "hvit_l_cells")
    assert sr.SETTINGS == {"model": "hvit_b_cells", "take_neighbours": False}


def test_run_now_calls_done_or_failed():
    got = []
    sr.run_now(lambda: 5, got.append, lambda exc: got.append(("failed", exc)))
    err = SamWorkerError("boom")

    def job():
        raise err

    sr.run_now(job, got.append, lambda exc: got.append(("failed", exc)))
    assert got == [5, ("failed", err)]


def test_refine_prompt_widest_slice_not_avoided():
    block = make_labels()[W_L]
    z, mask = sr.refine_prompt(block, L, avoid_z=[])
    assert z == 11 - 7 and np.array_equal(mask, block[z] == L)
    z, mask = sr.refine_prompt(block, L, avoid_z=[4])
    assert z == 12 - 7 and mask.sum() == 100 and mask.shape == block.shape[1:]
    with pytest.raises(ValueError):
        sr.refine_prompt(block, L, avoid_z=[2, 3, 4, 5, 6])
    with pytest.raises(ValueError):
        sr.refine_prompt(block, 7, avoid_z=[])


def test_fake_client_default_answer():
    client = FakeClient()
    window = np.zeros((4, 10, 10), np.float32)
    plane = np.zeros((10, 10), bool)
    plane[2:4, 2:4] = True
    masks, encoded, seconds = client.segment(
        window=window,
        objects=[
            {"id": 1, "zyx": [[0, 9, 5], [1, 1, 1]], "labels": [1, 0]},
            {"id": 2, "zyx": [[2, 2, 2]], "labels": [0]},
        ],
        norm_bounds=None,
        model="m",
        mask_prompts=[{"id": 2, "z": 1, "mask": plane}],
    )
    assert np.array_equal(masks[1], box((0, 9, 5), shape=(4, 10, 10)))
    assert np.array_equal(masks[2], np.broadcast_to(plane, (4, 10, 10)))
    assert encoded is True and seconds == 0.01 and len(client.calls) == 1
    assert client.calls[0]["window"] is window and client.available() == (True, "ok")


# --- submit -------------------------------------------------------------------------


def test_object_on_background_adds_label(repair, labels, log):
    original = labels.copy()
    assert repair.submit("object", np.array([BG]), labels, log.ok, log.fail) is None
    expected = original.copy()
    expected[box(BG)] = 3
    assert np.array_equal(labels, expected) and labels[BG] == 3
    assert repair.open.mode == "object" and repair.open.target == 0
    assert repair.open.new_id == 3 and repair.open.window == W_BG
    assert np.array_equal(repair.open.before, original[W_BG])
    assert log.failed == [] and len(log.applied) == 1 and not repair.busy


@pytest.mark.parametrize("transpose", [False, True])
def test_object_on_label_targets_it(labels, log, transpose):
    image, click, window = IMAGE, ON_L, W_L
    if transpose:  # long X axis instead of long Y: the X start is then > 0
        labels = np.ascontiguousarray(labels.transpose(0, 2, 1))
        image = np.ascontiguousarray(IMAGE.transpose(0, 2, 1))
        click = (ON_L[0], ON_L[2], ON_L[1])
        window = (W_L[0], W_L[2], W_L[1])
    client = FakeClient()
    repair = sr.SamRepair(image, VOX, lambda: BOUNDS, client)
    original = labels.copy()
    assert (
        repair.submit("object", np.array([click], float), labels, log.ok, log.fail)
        is None
    )
    assert repair.open.target == L and repair.open.new_id is None
    assert repair.open.window == window
    call = client.calls[0]
    local = in_window(click, window)
    assert local == ([4, 206, 20] if not transpose else [4, 20, 206])
    assert call["objects"] == [{"id": 1, "zyx": [local], "labels": [1]}]
    assert all(type(v) is int for v in call["objects"][0]["zyx"][0])
    assert type(call["objects"][0]["id"]) is int
    assert np.array_equal(call["window"], image[window])
    assert call["window"].flags["C_CONTIGUOUS"]
    assert call["norm_bounds"] == BOUNDS and call["mask_prompts"] is None
    assert call["model"] == "hvit_b_cells" and call["early_stop_patience"] == 2
    # L becomes the SAM box; M and everything else is kept.
    sam = box(click, shape=labels.shape)
    assert np.array_equal(labels == L, sam)
    assert np.array_equal(labels == M, original == M)


def test_split_requires_same_label(repair, labels, client, log):
    original = labels.copy()
    msg = repair.submit("split", np.array(CLICKS_IN_L_AND_M), labels, log.ok, log.fail)
    assert "same label" in msg
    assert client.calls == []
    msg = repair.submit("split", np.array([BG, ON_L]), labels, log.ok, log.fail)
    assert "same label" in msg and client.calls == []
    assert np.array_equal(labels, original) and repair.open is None


def test_split_divides_label(repair, labels, client, log):
    original = labels.copy()
    clicks = np.array([SPLIT_A, SPLIT_B])
    assert repair.submit("split", clicks, labels, log.ok, log.fail) is None
    objects = client.calls[0]["objects"]
    assert [o["id"] for o in objects] == [1, 2]
    assert objects[0]["zyx"] == [in_window(SPLIT_A, W_L)]
    assert objects[1]["zyx"] == [in_window(SPLIT_B, W_L)]
    assert labels[SPLIT_A] == L and labels[SPLIT_B] == 3
    assert repair.open.mode == "split" and repair.open.new_id == 3
    # Only L is divided: no volume lost, nothing else changed.
    assert np.array_equal(np.isin(labels, (L, 3)), original == L)
    assert np.array_equal(labels == M, original == M)
    info, msg = log.applied[0]
    assert info["label"] == 3 and "SAM Split" in msg


def test_split_negative_goes_to_nearest_positive_in_um(repair, labels, client, log):
    # In voxels N is nearer to B (2.2 vs 8), in um nearer to A (4 um vs 10 um).
    neg = (11, 250, 22)
    assert repair.background(neg, labels, log.ok, log.fail) == "pending"
    repair.submit("split", np.array([SPLIT_A, SPLIT_B]), labels, log.ok, log.fail)
    a, b = client.calls[0]["objects"]
    assert a == {
        "id": 1,
        "zyx": [in_window(SPLIT_A, W_L), in_window(neg, W_L)],
        "labels": [1, 0],
    }
    assert b == {"id": 2, "zyx": [in_window(SPLIT_B, W_L)], "labels": [1]}


def test_refine_mask_on_widest_slice_without_negatives(repair, labels, client, log):
    neg = (11, 250, 50)  # background, on L's widest slice
    assert repair.background(neg, labels, log.ok, log.fail) == "pending"
    assert (
        repair.submit("refine", np.array([[12, 250, 20]]), labels, log.ok, log.fail)
        is None
    )
    call = client.calls[0]
    assert call["objects"] == [{"id": 1, "zyx": [in_window(neg, W_L)], "labels": [0]}]
    (prompt,) = call["mask_prompts"]
    assert prompt["id"] == 1 and prompt["z"] == 12 - 7 and type(prompt["z"]) is int
    assert np.array_equal(prompt["mask"], make_labels()[12, 44:300, 0:64] == L)
    # The fake extends the slice's mask through W: L is that column now.
    expected = np.zeros(SHAPE, bool)
    expected[7:16, 245:255, 15:25] = True
    assert np.array_equal(labels == L, expected)
    assert repair.open.mode == "refine" and repair.open.negatives == [neg]
    assert log.applied[0][0]["negatives"] == 1 and repair.pending == []


def test_refine_refused_without_free_slice(repair, labels, client, log):
    for z in HALVES:
        repair.background((z, 250, 55), labels, log.ok, log.fail)
    msg = repair.submit("refine", np.array([ON_L]), labels, log.ok, log.fail)
    assert "refused" in msg and "negative" in msg
    assert client.calls == [] and len(repair.pending) == 5 and not repair.busy


def test_refine_on_background_refused(repair, labels, client, log):
    msg = repair.submit("refine", np.array([BG]), labels, log.ok, log.fail)
    assert "refused" in msg and "label" in msg and client.calls == []


def test_click_outside_image_refused(repair, labels, client, log):
    ok, fail = log.ok, log.fail
    for bad in ([[-1, 5, 5]], [[25, 5, 5]], [[5, 5, 64]]):
        assert "outside the image" in repair.submit(
            "object", np.array(bad), labels, ok, fail
        )
    assert (
        repair.background((5, -2, 5), labels, ok, fail).startswith("refused")
        and client.calls == []
    )
    assert repair.pending == []


def test_wrong_click_count_refused(repair, labels, client, log):
    assert "2 clicks" in repair.submit(
        "split", np.array([ON_L]), labels, log.ok, log.fail
    )
    msg = repair.submit("object", np.array([BG, NEG1]), labels, log.ok, log.fail)
    assert "1 click" in msg and client.calls == []
    assert "unknown mode" in repair.submit(
        "grow", np.array([BG]), labels, log.ok, log.fail
    )


def test_info_and_message(repair, labels, log):
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    info, msg = log.applied[0]
    assert info["window"] == W_BG and info["mode"] == "object"
    assert info["model"] == "hvit_b_cells" and info["seconds"] == 0.01
    assert info["negatives"] == 0 and info["label"] == 3 and info["touched"] == [3]
    assert "SAM Object" in msg and "label 3" in msg and "7x256x64" in msg
    assert "0.01 s" in msg and "rerun" not in msg and msg.isascii()
    repair.background(NEG1, labels, log.ok, log.fail)
    info, msg = log.applied[1]
    assert info["negatives"] == 1 and "SAM Object rerun" in msg and "1 negative" in msg
    assert msg.isascii()


def test_id_overflow_refused(client, log):
    labels = np.zeros(SHAPE, np.uint8)
    labels[20, 5, 5] = 255
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client)
    assert repair.submit("object", np.array([BG]), labels, log.ok, log.fail) is None
    assert len(log.failed) == 1 and "uint8" in log.failed[0] and log.applied == []
    assert (labels != 0).sum() == 1 and repair.open is None


@pytest.mark.parametrize(
    "respond, text",
    [
        (empty_answer, "no change"),
        (raise_error, "timed out"),
        (
            lambda call: ({1: box((0, 0, 0), shape=call["window"].shape)}, True, 0.1),
            "refused",
        ),
    ],
)
def test_first_run_failure_changes_nothing(labels, log, respond, text):
    client = FakeClient(respond=respond)
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client)
    repair.background(FAR, labels, log.ok, log.fail)
    original = labels.copy()
    assert repair.submit("object", np.array([ON_L]), labels, log.ok, log.fail) is None
    assert len(client.calls) == 1 and log.applied == [] and len(log.failed) == 1
    assert text in log.failed[0] and log.failed[0].isascii()
    assert np.array_equal(labels, original) and labels.dtype == original.dtype
    assert repair.open is None and repair.undo(labels) is None and not repair.busy
    assert repair.pending == [FAR]  # not consumed by a run that did not apply


def test_failed_submit_keeps_previous_undo(labels, log):
    client = FakeClient(respond=sequence(box_answer, empty_answer))
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client)
    original = labels.copy()
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    repair.submit("object", np.array([ON_L]), labels, log.ok, log.fail)
    assert "no change" in log.failed[0] and repair.open is None
    assert repair.undo(labels) == W_BG and np.array_equal(labels, original)


def test_new_submit_replaces_operation_and_undo_block(repair, labels, log):
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    after_first = labels.copy()
    repair.submit("object", np.array([ON_L]), labels, log.ok, log.fail)
    assert repair.open.target == L and repair.open.window == W_L
    assert repair.undo(labels) == W_L and np.array_equal(labels, after_first)
    assert repair.undo(labels) is None and np.array_equal(labels, after_first)


# --- SAM Background: reruns and pending clicks -----------------------------------


def test_background_rerun_restores_and_replaces(labels, log):
    client = FakeClient(
        respond=sequence(
            lambda c: box_answer(c, half=3), lambda c: box_answer(c, half=1)
        )
    )
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client)
    original = labels.copy()
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    assert (labels == 3).sum() == 7**3
    assert repair.background(NEG1, labels, log.ok, log.fail) == "rerun"
    expected = original.copy()
    expected[box(BG, half=1)] = 3  # voxels only in the 7^3 box are back to `before`
    assert np.array_equal(labels, expected)
    assert repair.open.negatives == [NEG1] and len(client.calls) == 2


def test_negatives_accumulate(repair, labels, client, log):
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    assert repair.background(NEG1, labels, log.ok, log.fail) == "rerun"
    assert repair.background(np.array(NEG2, float), labels, log.ok, log.fail) == "rerun"
    assert client.calls[1]["objects"] == [
        {"id": 1, "zyx": [in_window(BG, W_BG), in_window(NEG1, W_BG)], "labels": [1, 0]}
    ]
    assert client.calls[2]["objects"] == [
        {
            "id": 1,
            "zyx": [in_window(BG, W_BG), in_window(NEG1, W_BG), in_window(NEG2, W_BG)],
            "labels": [1, 0, 0],
        }
    ]
    assert repair.open.negatives == [NEG1, NEG2]
    assert all(type(v) is int for v in repair.open.negatives[1])
    assert log.applied[-1][0]["negatives"] == 2 and "2 negatives" in log.applied[-1][1]


def test_undo_after_reruns_restores_before_original(repair, labels, log):
    original = labels.copy()
    repair.submit("object", np.array([ON_L]), labels, log.ok, log.fail)
    assert repair.background((11, 100, 50), labels, log.ok, log.fail) == "rerun"
    assert repair.background((12, 200, 50), labels, log.ok, log.fail) == "rerun"
    assert not np.array_equal(labels, original)
    assert repair.undo(labels) == W_L
    assert np.array_equal(labels, original)
    assert repair.open is None
    assert repair.undo(labels) is None and np.array_equal(labels, original)


def test_close_ends_rerun(repair, labels, client, log):
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    repair.close()
    assert repair.open is None
    assert repair.background(NEG1, labels, log.ok, log.fail) == "pending"
    assert len(client.calls) == 1 and repair.pending == [NEG1]
    repair.submit("object", np.array([(5, 110, 40)]), labels, log.ok, log.fail)
    sent = client.calls[1]["objects"][0]
    assert sent["labels"] == [1, 0] and sent["zyx"][1] == in_window(NEG1, W_BG)
    assert repair.open.negatives == [NEG1] and repair.pending == []


def test_close_keeps_undo(repair, labels, log):
    original = labels.copy()
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    repair.close()
    assert repair.undo(labels) == W_BG and np.array_equal(labels, original)


def test_forget_drops_operation_undo_and_pending(repair, labels, log):
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    after = labels.copy()
    assert repair.background(FAR, labels, log.ok, log.fail) == "pending"
    repair.forget()
    assert repair.open is None and repair.pending == []
    assert repair.undo(labels) is None and np.array_equal(labels, after)


def test_pending_outside_window_dropped_with_note(repair, labels, client, log):
    assert repair.background(FAR, labels, log.ok, log.fail) == "pending"
    assert repair.background(NEG1, labels, log.ok, log.fail) == "pending"
    assert repair.pending == [FAR, NEG1]
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    info, msg = log.applied[0]
    assert "1 pending negative click outside the window dropped" in msg
    assert client.calls[0]["objects"][0]["zyx"] == [
        in_window(BG, W_BG),
        in_window(NEG1, W_BG),
    ]
    assert info["negatives"] == 1 and repair.open.negatives == [NEG1]
    assert repair.pending == []


def test_background_outside_open_window_is_pending(repair, labels, client, log):
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    after = labels.copy()
    assert repair.background(FAR, labels, log.ok, log.fail) == "pending"
    assert repair.pending == [FAR] and len(client.calls) == 1
    assert repair.open is not None and repair.open.negatives == []
    assert np.array_equal(labels, after)


def test_empty_rerun_keeps_previous_result(labels, log):
    client = FakeClient(respond=sequence(box_answer, empty_answer))
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client)
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    after_first = labels.copy()
    assert repair.background(NEG1, labels, log.ok, log.fail) == "rerun"
    assert len(log.failed) == 1 and "no change" in log.failed[0]
    assert np.array_equal(labels, after_first)
    assert repair.open is not None and repair.open.negatives == []


def test_failed_rerun_keeps_previous_result(labels, log):
    client = FakeClient(respond=sequence(box_answer, raise_error))
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client)
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    after_first = labels.copy()
    assert repair.background(NEG1, labels, log.ok, log.fail) == "rerun"
    assert len(log.failed) == 1 and "timed out" in log.failed[0]
    assert "previous run" in log.failed[0] and len(log.applied) == 1
    assert np.array_equal(labels, after_first)
    assert repair.open is not None and repair.open.negatives == [] and not repair.busy


def test_refused_rerun_puts_previous_result_back(labels, log):
    def miss_l(call):  # a mask that does not touch L: apply_sam_object refuses
        return {1: box((0, 0, 0), shape=call["window"].shape)}, True, 0.01

    client = FakeClient(respond=sequence(box_answer, miss_l))
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client)
    original = labels.copy()
    repair.submit("object", np.array([ON_L]), labels, log.ok, log.fail)
    after_first = labels.copy()
    assert not np.array_equal(after_first, original)
    assert repair.background((11, 100, 50), labels, log.ok, log.fail) == "rerun"
    assert len(log.failed) == 1 and "refused" in log.failed[0]
    assert np.array_equal(labels, after_first)
    assert repair.open is not None and repair.open.negatives == []
    assert repair.undo(labels) == W_L and np.array_equal(labels, original)


@pytest.mark.parametrize("mode", ["object", "split"])
def test_new_object_id_stable_across_reruns(repair, labels, log, mode):
    clicks = np.array([BG]) if mode == "object" else np.array([SPLIT_A, SPLIT_B])
    neg = NEG1 if mode == "object" else (11, 100, 50)
    repair.submit(mode, clicks, labels, log.ok, log.fail)
    assert repair.open.new_id == 3 and (labels == 3).any()
    labels[20, 5, 5] = 9  # a higher id outside the window
    assert repair.background(neg, labels, log.ok, log.fail) == "rerun"
    assert log.failed == [] and repair.open.new_id == 3
    assert (labels == 3).any() and not (labels == 10).any()
    assert log.applied[-1][0]["label"] == 3


def test_take_neighbours_setting_used(labels, log):
    near_m = (11, 250, 45)  # background; its 5^3 box covers 25 voxels of M at x=43
    results = {}
    for take in (False, True):
        sr.SETTINGS["take_neighbours"] = take
        lab = make_labels()
        repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, FakeClient())
        repair.submit("object", np.array([near_m]), lab, log.ok, log.fail)
        assert repair.open.take_neighbours is take
        results[take] = (lab, log.applied[-1][0])
    lab, info = results[False]
    assert np.array_equal(lab == M, labels == M) and info["neighbours_lost"] == {}
    lab, info = results[True]
    assert info["neighbours_lost"] == {M: 25} and info["touched"] == [3, M]
    assert (labels == M).sum() - (lab == M).sum() == 25
    assert np.array_equal(lab == 3, box(near_m))


def test_rerun_uses_operation_model(repair, labels, client, log):
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    sr.SETTINGS["model"] = "hvit_s_cells"
    sr.SETTINGS["take_neighbours"] = True
    repair.background(NEG1, labels, log.ok, log.fail)
    assert [c["model"] for c in client.calls] == ["hvit_b_cells", "hvit_b_cells"]
    assert repair.open.model == "hvit_b_cells" and repair.open.take_neighbours is False
    assert log.applied[-1][0]["model"] == "hvit_b_cells"
    repair.submit("object", np.array([ON_L]), labels, log.ok, log.fail)
    assert client.calls[-1]["model"] == "hvit_s_cells"
    assert repair.open.model == "hvit_s_cells" and repair.open.take_neighbours is True


# --- busy -----------------------------------------------------------------------------


def test_busy_refuses(labels, log):
    client, runner = FakeClient(), DeferredRunner()
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client, run=runner)
    original = labels.copy()
    assert repair.submit("object", np.array([BG]), labels, log.ok, log.fail) is None
    assert repair.busy and runner.pending and client.calls == []
    assert np.array_equal(labels, original)  # the labels change only when done
    assert "busy" in repair.submit("object", np.array([ON_L]), labels, log.ok, log.fail)
    assert repair.background(NEG1, labels, log.ok, log.fail) == "refused: busy"
    assert repair.undo(labels) is None and repair.pending == []
    runner.finish()
    assert not repair.busy and not runner.pending and len(client.calls) == 1
    assert labels[BG] == 3 and repair.open is not None and len(log.applied) == 1
    # A rerun is busy too until done.
    assert repair.background(NEG1, labels, log.ok, log.fail) == "rerun"
    assert repair.busy and repair.open.negatives == []
    runner.finish()
    assert not repair.busy and repair.open.negatives == [NEG1]


def test_busy_cleared_before_callbacks(labels):
    seen = []
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, FakeClient(respond=raise_error))
    repair.submit(
        "object",
        np.array([BG]),
        labels,
        lambda lab, info, msg: seen.append(repair.busy),
        lambda msg: seen.append(repair.busy),
    )
    assert seen == [False]


def test_edit_while_busy_discards_result(labels, log):
    client, runner = FakeClient(), DeferredRunner()
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client, run=runner)
    original = labels.copy()
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    repair.close()  # e.g. a brush stroke while SAM2 works
    runner.finish()
    assert np.array_equal(labels, original) and repair.open is None
    assert "discarded" in log.failed[-1] and not repair.busy
    # Same for a rerun in flight: labels stay as after the previous run.
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client, run=runner)
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    runner.finish()
    after_first = labels.copy()
    repair.background(NEG1, labels, log.ok, log.fail)
    labels[3, 3, 3] = 7  # the edit the brush made
    after_first[3, 3, 3] = 7
    repair.forget()
    runner.finish()
    assert np.array_equal(labels, after_first) and repair.open is None
    assert "discarded" in log.failed[-1] and repair.undo(labels) is None


# --- edits that did not call close() ---------------------------------------------


def test_in_place_edit_closes_operation_before_rerun(repair, labels, client, log):
    repair.submit("object", np.array([ON_L]), labels, log.ok, log.fail)
    labels[labels == M] = 0  # another tool deletes M inside W_L, no close()
    edited = labels.copy()
    neg = (11, 100, 50)
    msg = repair.background(neg, labels, log.ok, log.fail)
    assert msg.startswith("pending: ") and msg.isascii()
    assert "labels in the window changed since the SAM operation" in msg
    assert np.array_equal(labels, edited) and (labels == M).sum() == 0
    assert len(client.calls) == 1 and not repair.busy
    assert repair.open is None and repair.pending == [neg]
    # Undo is an explicit request: it still restores the window.
    assert repair.undo(labels) == W_L and np.array_equal(labels, make_labels())


def test_in_place_edit_while_in_flight_discards_result(labels, log):
    client, runner = FakeClient(), DeferredRunner()
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client, run=runner)
    repair.submit("object", np.array([ON_L]), labels, log.ok, log.fail)
    labels[labels == M] = 0  # edited in place while SAM2 works, no close()
    edited = labels.copy()
    runner.finish()
    assert np.array_equal(labels, edited) and log.applied == []
    assert "discarded" in log.failed[-1] and "labels" in log.failed[-1]
    assert "changed" in log.failed[-1] and log.failed[-1].isascii()
    assert repair.open is None and not repair.busy and repair.undo(labels) is None
    # A rerun in flight: the labels stay as edited and the operation closes.
    labels = make_labels()
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client, run=runner)
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    runner.finish()
    assert repair.background(NEG1, labels, log.ok, log.fail) == "rerun"
    labels[4, 100, 40] = M  # inside W_BG and inside the box of label 3
    edited = labels.copy()
    runner.finish()
    assert np.array_equal(labels, edited) and len(log.applied) == 1
    assert "discarded" in log.failed[-1] and "changed" in log.failed[-1]
    assert repair.open is None and not repair.busy


def test_edit_outside_window_keeps_rerun(repair, labels, client, log):
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    labels[20, 5, 5] = 9  # outside W_BG
    assert repair.background(NEG1, labels, log.ok, log.fail) == "rerun"
    assert len(client.calls) == 2 and log.failed == []


def test_drop_pending_keeps_undo(repair, labels, log):
    original = labels.copy()
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    assert repair.background(FAR, labels, log.ok, log.fail) == "pending"
    repair.close()
    repair.drop_pending()
    assert repair.pending == [] and repair.open is None
    assert repair.undo(labels) == W_BG and np.array_equal(labels, original)


# --- window reuse -----------------------------------------------------------------


@pytest.mark.parametrize(
    "click, fresh",
    [
        ((5, 150, 40), (slice(2, 9), slice(22, 278), slice(0, 64))),
        ((5, 239, 60), (slice(2, 9), slice(44, 300), slice(0, 64))),
    ],
)
def test_new_operation_inside_previous_window_reuses_it(labels, log, click, fresh):
    # Alone the click gets the window `fresh`; with the XY pad and the Z margin
    # it lies inside W_BG, so the second operation gets W_BG and its embeddings.
    alone = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, FakeClient())
    alone.submit("object", np.array([click]), make_labels(), log.ok, log.fail)
    assert alone.open.window == fresh
    client = FakeClient()
    repair = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, client)
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    repair.submit("object", np.array([click]), labels, log.ok, log.fail)
    assert repair.open.window == W_BG and log.applied[-1][0]["window"] == W_BG
    assert np.array_equal(client.calls[1]["window"], IMAGE[W_BG])
    assert client.calls[1]["objects"][0]["zyx"] == [in_window(click, W_BG)]


@pytest.mark.parametrize(
    "click, fresh",
    [
        ((5, 240, 40), (slice(2, 9), slice(44, 300), slice(0, 64))),  # Y pad out
        ((6, 120, 40), (slice(3, 10), slice(0, 256), slice(0, 64))),  # Z margin out
        (ON_L, W_L),  # the target's bbox and margin
    ],
)
def test_new_operation_outside_previous_window_gets_its_own(
    repair, labels, client, log, click, fresh
):
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    repair.submit("object", np.array([click]), labels, log.ok, log.fail)
    assert repair.open.window == fresh
    assert np.array_equal(client.calls[1]["window"], IMAGE[fresh])


def test_new_controller_does_not_reuse_previous_window(labels, log):
    first = sr.SamRepair(IMAGE, VOX, lambda: BOUNDS, FakeClient())
    first.submit("object", np.array([BG]), labels, log.ok, log.fail)
    # the widget builds a new controller when the crop review swaps the image
    second = sr.SamRepair(IMAGE.copy(), VOX, lambda: BOUNDS, FakeClient())
    second.submit("object", np.array([(5, 150, 40)]), labels, log.ok, log.fail)
    assert second.open.window == (slice(2, 9), slice(22, 278), slice(0, 64))


def test_window_sent_is_a_copy_in_crop_mode(log):
    # 200 x 64 px: the window covers the whole Y and X extent, as in crop mode
    image = np.ascontiguousarray(IMAGE[:, :200])
    labels = np.ascontiguousarray(make_labels()[:, :200])
    client = FakeClient()
    repair = sr.SamRepair(image, VOX, lambda: BOUNDS, client)
    repair.submit("object", np.array([BG]), labels, log.ok, log.fail)
    window = repair.open.window
    assert window == (slice(2, 9), slice(0, 200), slice(0, 64))
    sent = client.calls[0]["window"]
    assert np.array_equal(sent, image[window]) and sent.flags["C_CONTIGUOUS"]
    assert not np.shares_memory(sent, image)
