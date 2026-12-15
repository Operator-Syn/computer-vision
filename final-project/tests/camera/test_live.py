"""Behavioural tests for the live preview and its optional model label.

Every test runs on synthetic frames and a fake window: no camera is opened and
no OpenCV window is created. The point of the label is that it is a demo, so the
tests pin the caption along with the pose, and pin that a pose from before the
player left is never revived.
"""

from __future__ import annotations

import csv
import inspect
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="the labelled preview needs the train dependency group")

from torch import Tensor, nn  # noqa: E402

import totbb.camera.live as live  # noqa: E402
import totbb.inference.predict as predict_module  # noqa: E402
from totbb.camera import capture  # noqa: E402
from totbb.camera.background import BackgroundModel  # noqa: E402
from totbb.camera.silhouette import Silhouette, extract  # noqa: E402
from totbb.data.dataset import POSES  # noqa: E402
from totbb.data.normalise import canonical_mask  # noqa: E402
from totbb.inference.predict import Prediction, Smoother, preprocess  # noqa: E402
from totbb.training.train import build_model  # noqa: E402

WIDTH, HEIGHT = 240, 320
ROOM_VALUE = 60
FIGURE_VALUE = 240


def empty_room() -> np.ndarray:
    """A uniform, evenly lit frame with nobody in it."""
    return np.full((HEIGHT, WIDTH, 3), ROOM_VALUE, dtype=np.uint8)


def with_person() -> np.ndarray:
    """A tall asymmetric blob: torso, head, and one arm out to the left.

    The arm is what makes the shape asymmetric, so a horizontally mirrored mask
    is a different array and a test can tell the two apart.
    """
    frame = empty_room()
    frame[80:260, 95:145] = FIGURE_VALUE
    frame[55:85, 105:135] = FIGURE_VALUE
    frame[110:150, 55:95] = FIGURE_VALUE
    return frame


def learned_background() -> BackgroundModel:
    """A background model that has seen nothing but the empty room."""
    background = BackgroundModel(settle_frames=3)
    for _ in range(3):
        background.learn(empty_room())
    return background


def person_silhouette() -> Silhouette:
    silhouette = extract(learned_background().foreground(with_person()))
    assert silhouette is not None
    return silhouette


class RecordingModel(nn.Module):
    """A stand-in network that records its input and returns fixed logits."""

    def __init__(self, logits: list[float] | None = None) -> None:
        super().__init__()
        self.logits = logits if logits is not None else [0.0] * len(POSES)
        self.inputs: list[Tensor] = []

    def forward(self, images: Tensor) -> Tensor:
        self.inputs.append(images.clone())
        return torch.tensor([self.logits], dtype=torch.float32)


class SequenceModel(nn.Module):
    """Return the next logits in a fixed list, holding the last one."""

    def __init__(self, sequence: list[str]) -> None:
        super().__init__()
        self.sequence = sequence
        self.calls = 0

    def forward(self, images: Tensor) -> Tensor:
        pose = self.sequence[min(self.calls, len(self.sequence) - 1)]
        self.calls += 1
        logits = [-8.0] * len(POSES)
        logits[POSES.index(pose)] = 12.0
        return torch.tensor([logits], dtype=torch.float32)


def test_classify_without_player_returns_none_and_resets() -> None:
    """No silhouette means no label, and the window must not carry over."""
    model = SequenceModel([POSES[0], POSES[0], POSES[1]])
    smoother = Smoother(3)
    silhouette = person_silhouette()

    for _ in range(3):
        live.classify(model, smoother, silhouette)  # a full window of "standing"

    assert live.classify(model, smoother, None) is None

    # A fresh window holds only this prediction. If the old one survived, the
    # mean of three standing vectors and one sitting vector would still be
    # standing, which is what the player must never see after walking away.
    prediction = live.classify(model, smoother, silhouette)
    assert prediction is not None
    assert prediction.pose == POSES[1]
    assert prediction.probability > 0.99


def test_classify_hands_the_model_a_canonical_unflipped_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole segmentation path must end in a binary 128x128 figure."""
    silhouette = person_silhouette()
    expected_mask = canonical_mask(silhouette)
    captured: dict[str, np.ndarray] = {}
    real_predict = predict_module.predict

    def recording_predict(model: nn.Module, mask: np.ndarray) -> Prediction:
        captured["mask"] = mask
        return real_predict(model, mask)

    monkeypatch.setattr(predict_module, "predict", recording_predict)
    model = RecordingModel([0.0, 0.0, 8.0, 0.0])

    prediction = live.classify(model, Smoother(1), silhouette)

    assert prediction is not None
    assert prediction.pose in POSES
    mask = captured["mask"]
    assert mask.dtype == np.uint8
    assert mask.shape == (128, 128)
    assert set(np.unique(mask).tolist()) == {0, 255}
    assert np.count_nonzero(mask) > 500
    assert np.array_equal(mask, expected_mask)

    # The recorded asymmetric figure must not be mirrored on the way in.
    assert len(model.inputs) == 1
    assert torch.equal(model.inputs[0], preprocess(expected_mask).unsqueeze(0))


def test_smoother_averages_the_window_and_resets_after_a_pause() -> None:
    """K=3 with two standing frames then one sitting stays standing."""
    standing, sitting = POSES[0], POSES[1]
    model = SequenceModel([standing, standing, sitting, sitting])
    smoother = Smoother(3)
    silhouette = person_silhouette()

    live.classify(model, smoother, silhouette)
    live.classify(model, smoother, silhouette)
    third = live.classify(model, smoother, silhouette)
    assert third is not None
    assert third.pose == standing
    assert third.probability == pytest.approx(2 / 3, abs=0.01)

    assert live.classify(model, smoother, None) is None
    after = live.classify(model, smoother, silhouette)
    assert after is not None
    assert after.pose == sitting
    assert after.probability > 0.99


def test_recalibrate_key_resets_the_smoother() -> None:
    """Pressing c forgets the label window along with the reference."""
    background = learned_background()
    assert background.is_ready
    model = SequenceModel([POSES[0], POSES[1]])
    smoother = Smoother(3)
    silhouette = person_silhouette()

    live.classify(model, smoother, silhouette)

    live.handle_key(ord("c"), background, smoother)

    assert not background.is_ready
    after = live.classify(model, smoother, silhouette)
    assert after is not None
    assert after.pose == POSES[1]
    assert after.probability > 0.99


def test_label_always_carries_the_caption(monkeypatch: pytest.MonkeyPatch) -> None:
    """A label is never drawn without saying it is a demo."""
    low = live.decide_label(Prediction(POSES[0], 0.0, (1.0, 0.0, 0.0, 0.0)), False, 0.0)
    assert live.CAPTION in live.label_lines(low)
    assert live.label_lines(live.decide_label(None, False, live.DEFAULT_MIN_CONFIDENCE)) == [live.CAPTION]
    assert f"{POSES[0]}  0%" in live.label_lines(low)

    drawn: list[tuple[str, tuple[int, int, int]]] = []
    real_put_text = cv2.putText

    def recording_put_text(
        image: np.ndarray,
        text: str,
        org: tuple[int, int],
        font: int,
        scale: float,
        colour: tuple[int, int, int],
        thickness: int = 1,
        line_type: int = cv2.LINE_AA,
    ) -> None:
        drawn.append((text, colour))
        real_put_text(image, text, org, font, scale, colour, thickness, line_type)

    monkeypatch.setattr(cv2, "putText", recording_put_text)
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    live.draw_label(frame, low)

    texts = [text for text, _ in drawn]
    assert live.CAPTION in texts
    assert (f"{POSES[0]}  0%", live.ACCEPTED_COLOUR) in drawn


def _rightmost(pixels: np.ndarray) -> int:
    """The largest column index where the 2-D mask is true."""
    return int(np.nonzero(pixels)[1].max())


def test_draw_label_outline_stays_within_three_pixels_of_the_fill() -> None:
    """The outline must not spell out a second, wider version of the text."""
    frame = np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8)
    label = live.decide_label(None, False, live.DEFAULT_MIN_CONFIDENCE)

    live.draw_label(frame, label)

    changed = np.any(frame != 128, axis=2)
    fill = np.all(frame == live.CAPTION_COLOUR, axis=2)
    assert changed.sum() > 0
    assert fill.sum() > 0
    assert abs(_rightmost(changed) - _rightmost(fill)) <= 3


def test_annotate_outline_stays_within_three_pixels_of_the_fill() -> None:
    """The diagnostic rows use the same outline rule as the caption."""
    frame = np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8)

    live._annotate(frame, [live.CAPTION], live.ACCEPTED_COLOUR)

    changed = np.any(frame != 128, axis=2)
    fill = np.all(frame == live.ACCEPTED_COLOUR, axis=2)
    assert changed.sum() > 0
    assert fill.sum() > 0
    assert abs(_rightmost(changed) - _rightmost(fill)) <= 3


def _first_row_colours(label: live.Label) -> set[str]:
    """Return the named colours the row above the caption is drawn in."""
    named = {
        "accepted": live.ACCEPTED_COLOUR,
        "calibrating": live.CALIBRATING_COLOUR,
        "caption": live.CAPTION_COLOUR,
        "unsure": live.UNSURE_COLOUR,
    }
    background = np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8)
    live.draw_label(background, live.decide_label(None, False, live.DEFAULT_MIN_CONFIDENCE))
    frame = background.copy()
    live.draw_label(frame, label)

    first_row = np.any(frame != background, axis=2)
    pixels = frame[first_row]
    return {name for name, colour in named.items() if np.all(pixels == colour, axis=1).any()}


def test_an_unsure_row_is_drawn_in_its_own_colour() -> None:
    """The guess below the cutoff must not borrow the caption's grey."""
    unsure = live.decide_label(Prediction(POSES[1], 0.62, (0.1, 0.62, 0.2, 0.08)), False, live.DEFAULT_MIN_CONFIDENCE)

    assert _first_row_colours(unsure) == {"unsure"}


def test_the_first_row_uses_a_different_colour_for_each_status() -> None:
    """Labelled, unsure and cut off are three states the eye must tell apart."""
    raw = Prediction(POSES[2], 0.93, (0.01, 0.01, 0.93, 0.05))
    labels = {
        "labelled": live.decide_label(raw, False, live.DEFAULT_MIN_CONFIDENCE),
        "unsure": live.decide_label(
            Prediction(POSES[1], 0.62, (0.1, 0.62, 0.2, 0.08)), False, live.DEFAULT_MIN_CONFIDENCE
        ),
        "cut_off": live.decide_label(raw, True, live.DEFAULT_MIN_CONFIDENCE),
    }

    colours = {status: _first_row_colours(label) for status, label in labels.items()}

    assert colours == {"labelled": {"accepted"}, "unsure": {"unsure"}, "cut_off": {"calibrating"}}


def test_touches_edge_reports_each_frame_edge() -> None:
    """A box at any border is cut off, and a box inside is not."""
    frame_shape = (100, 200)

    assert live.touches_edge((0, 40, 20, 20), frame_shape, 2)
    assert live.touches_edge((180, 40, 20, 20), frame_shape, 2)
    assert live.touches_edge((50, 0, 20, 20), frame_shape, 2)
    assert live.touches_edge((50, 80, 20, 20), frame_shape, 2)
    assert not live.touches_edge((50, 40, 20, 20), frame_shape, 2)

    # The caller passes the colour frame's shape, not a two-tuple.
    assert live.touches_edge((0, 40, 20, 20), (100, 200, 3), 2)


def test_touches_edge_counts_the_margin_at_the_boundary() -> None:
    """Exactly `margin` pixels from an edge is already cut off."""
    frame_shape = (100, 200)

    assert live.touches_edge((2, 40, 20, 20), frame_shape, 2)
    assert not live.touches_edge((3, 40, 20, 20), frame_shape, 2)

    assert live.touches_edge((178, 40, 20, 20), frame_shape, 2)
    assert not live.touches_edge((177, 40, 20, 20), frame_shape, 2)

    assert live.touches_edge((50, 2, 20, 20), frame_shape, 2)
    assert not live.touches_edge((50, 3, 20, 20), frame_shape, 2)

    assert live.touches_edge((50, 78, 20, 20), frame_shape, 2)
    assert not live.touches_edge((50, 77, 20, 20), frame_shape, 2)


def test_touches_edge_uses_the_margin_it_is_given() -> None:
    """A box just inside the frame is still cut off when it sits inside the margin."""
    frame_shape = (100, 200)

    assert live.touches_edge((1, 40, 20, 20), frame_shape, 2)
    assert not live.touches_edge((1, 40, 20, 20), frame_shape, 0)


def test_decide_label_maps_every_status() -> None:
    """No player, a cut-off body, a weak label and a confident label each get one status."""
    confidence = live.DEFAULT_MIN_CONFIDENCE

    none = live.decide_label(None, False, confidence)
    assert (none.status, none.pose, none.probability) == ("none", None, None)

    raw = Prediction(POSES[2], 0.93, (0.01, 0.01, 0.93, 0.05))
    cut_off = live.decide_label(raw, True, confidence)
    assert (cut_off.status, cut_off.pose, cut_off.probability) == ("cut_off", None, None)

    unsure = live.decide_label(Prediction(POSES[1], 0.62, (0.1, 0.62, 0.2, 0.08)), False, confidence)
    assert (unsure.status, unsure.pose) == ("unsure", None)
    assert unsure.probability == pytest.approx(0.62)

    labelled = live.decide_label(raw, False, confidence)
    assert (labelled.status, labelled.pose) == ("labelled", POSES[2])
    assert labelled.probability == pytest.approx(0.93)


def test_decide_label_boundary_probability_is_labelled() -> None:
    """A probability exactly equal to the cutoff is good enough to show."""
    confidence = 0.8
    probabilities = (0.05, 0.05, 0.8, 0.1)

    at_cutoff = live.decide_label(Prediction(POSES[2], 0.8, probabilities), False, confidence)
    assert at_cutoff.status == "labelled"
    assert at_cutoff.pose == POSES[2]

    below = live.decide_label(Prediction(POSES[2], 0.799, probabilities), False, confidence)
    assert below.status == "unsure"
    assert below.pose is None

    # Zero turns the state off, so even a near-tie is labelled.
    off = live.decide_label(Prediction(POSES[0], 0.26, (0.26, 0.25, 0.25, 0.24)), False, 0.0)
    assert off.status == "labelled"
    assert off.pose == POSES[0]


def test_label_lines_read_the_status_not_just_the_probability() -> None:
    """Each status has its own first row, and the caption follows it."""
    raw = Prediction(POSES[2], 0.93, (0.01, 0.01, 0.93, 0.05))

    assert live.label_lines(live.decide_label(None, False, live.DEFAULT_MIN_CONFIDENCE)) == [live.CAPTION]
    assert live.label_lines(live.decide_label(raw, True, live.DEFAULT_MIN_CONFIDENCE)) == [
        "step back, body cut off",
        live.CAPTION,
    ]
    assert live.label_lines(
        live.decide_label(Prediction(POSES[1], 0.62, (0.1, 0.62, 0.2, 0.08)), False, live.DEFAULT_MIN_CONFIDENCE)
    ) == ["unsure  62%", live.CAPTION]
    assert live.label_lines(live.decide_label(raw, False, live.DEFAULT_MIN_CONFIDENCE)) == [
        f"{POSES[2]}  93%",
        live.CAPTION,
    ]


def test_log_cells_hide_the_pose_for_cut_off_and_unsure() -> None:
    """The status cell carries the decision, and only a labelled row names a pose."""
    raw = Prediction(POSES[2], 0.93, (0.01, 0.01, 0.93, 0.05))
    cut_off = live.decide_label(raw, True, live.DEFAULT_MIN_CONFIDENCE)
    assert live._label_cells(cut_off, raw) == ["", "", "0.010000", "0.010000", "0.930000", "0.050000", "cut_off"]

    weak = Prediction(POSES[1], 0.62, (0.1, 0.62, 0.2, 0.08))
    unsure = live.decide_label(weak, False, live.DEFAULT_MIN_CONFIDENCE)
    assert live._label_cells(unsure, weak) == ["", "0.620000", "0.100000", "0.620000", "0.200000", "0.080000", "unsure"]

    labelled = live.decide_label(raw, False, live.DEFAULT_MIN_CONFIDENCE)
    assert live._label_cells(labelled, raw)[0] == POSES[2]
    assert live._label_cells(labelled, raw)[-1] == "labelled"
    assert live._label_cells(live.decide_label(None, False, live.DEFAULT_MIN_CONFIDENCE), None) == [
        "",
        "",
        "",
        "",
        "",
        "",
        "none",
    ]


def test_classify_with_a_cut_off_body_resets_the_window_and_keeps_the_raw_scores() -> None:
    """A cut-off frame never feeds the smoother, so its pose cannot linger."""
    standing, sitting = POSES[0], POSES[1]
    model = SequenceModel([standing, standing, standing, sitting, sitting])
    smoother = Smoother(3)
    silhouette = person_silhouette()

    for _ in range(3):
        live.classify(model, smoother, silhouette)

    raw = live.classify(model, smoother, silhouette, cut_off=True)
    assert raw is not None
    assert raw.pose == sitting

    # If the cut-off frame had been averaged in, this mean would still be standing.
    after = live.classify(model, smoother, silhouette)
    assert after is not None
    assert after.pose == sitting
    assert after.probability > 0.99


def test_a_cut_off_frame_is_shown_as_a_warning_not_a_pose() -> None:
    """The label pipeline hides the raw pose when the body reaches the edge."""
    raw = Prediction(POSES[2], 0.99, (0.003, 0.003, 0.99, 0.004))
    bbox = (0, 40, 20, 20)
    cut_off = live.touches_edge(bbox, (100, 200), 2)
    label = live.decide_label(raw, cut_off, 0.8)

    assert cut_off
    assert label.status == "cut_off"
    rows = live.label_lines(label)
    assert "step back, body cut off" in rows
    assert not any(row.startswith(pose) for row in rows for pose in POSES)


def test_main_validates_min_confidence_and_passes_it_to_the_viewer() -> None:
    """The option is a fraction, and zero is allowed because it turns the state off."""
    calls: list[dict[str, Any]] = []

    def record(**kwargs: Any) -> int:
        calls.append(kwargs)
        return 0

    assert live.main([], run_viewer=record) == 0
    assert calls[-1]["min_confidence"] == live.DEFAULT_MIN_CONFIDENCE

    assert live.main(["--min-confidence", "0"], run_viewer=record) == 0
    assert calls[-1]["min_confidence"] == 0.0

    with pytest.raises(SystemExit) as too_high:
        live.main(["--min-confidence", "1.5"], run_viewer=record)
    assert too_high.value.code == 2

    with pytest.raises(SystemExit) as negative:
        live.main(["--min-confidence", "-0.1"], run_viewer=record)
    assert negative.value.code == 2


def test_run_refuses_min_confidence_outside_zero_to_one_before_the_camera_opens() -> None:
    """A bad cutoff fails fast, like a bad smoothing window, without touching the camera."""
    with pytest.raises(ValueError):
        live.run(
            device="/dev/totbb-no-such-camera", settle=3, mirror=False, min_confidence=1.5, lock_exposure_enabled=False
        )

    with pytest.raises(ValueError):
        live.run(
            device="/dev/totbb-no-such-camera", settle=3, mirror=False, min_confidence=-0.1, lock_exposure_enabled=False
        )


def test_a_nan_min_confidence_is_refused_before_the_camera_opens_and_by_the_parser() -> None:
    """NaN compares false against both bounds, so an ordered range check would let it through."""
    with pytest.raises(ValueError):
        live.run(
            device="/dev/totbb-no-such-camera",
            settle=3,
            mirror=False,
            min_confidence=float("nan"),
            lock_exposure_enabled=False,
        )

    with pytest.raises(SystemExit) as refused:
        live.main(["--min-confidence", "nan"], run_viewer=_forbid_viewer)
    assert refused.value.code == 2


class FakeCamera:
    """A camera that replays a fixed list of frames and records its lifecycle."""

    def __init__(self, device: str, frames: list[np.ndarray]) -> None:
        self.device = device
        self.frames = frames
        self.index = 0
        self.entered = False
        self.exited = False

    def __enter__(self) -> FakeCamera:
        self.entered = True
        return self

    def __exit__(self, *exception: object) -> bool:
        self.exited = True
        return False

    def read(self) -> np.ndarray:
        frame = self.frames[min(self.index, len(self.frames) - 1)]
        self.index += 1
        return frame.copy()


def _install_camera(monkeypatch: pytest.MonkeyPatch, frames: list[np.ndarray]) -> list[FakeCamera]:
    """Replace the camera with one that replays a fixed list of frames."""
    cameras: list[FakeCamera] = []

    def factory(device: str) -> FakeCamera:
        camera = FakeCamera(device, frames)
        cameras.append(camera)
        return camera

    monkeypatch.setattr(live, "Camera", factory)
    return cameras


@dataclass
class Window:
    """What the fake window saw: frames, the text on each, teardown count."""

    shown: list[np.ndarray] = field(default_factory=list)
    drawn: list[list[str]] = field(default_factory=list)
    destroyed: int = 0
    named: list[tuple[str, int]] = field(default_factory=list)
    events: list[str] = field(default_factory=list)


def _install_window(monkeypatch: pytest.MonkeyPatch, quit_after: int) -> Window:
    """Capture what the loop draws; quit after a fixed number of frames."""
    window = Window()
    current: list[str] = []
    keys = {"count": 0}
    real_put_text = cv2.putText

    def recording_put_text(
        image: np.ndarray,
        text: str,
        org: tuple[int, int],
        font: int,
        scale: float,
        colour: tuple[int, int, int],
        thickness: int = 1,
        line_type: int = cv2.LINE_AA,
    ) -> None:
        current.append(str(text))
        real_put_text(image, text, org, font, scale, colour, thickness, line_type)

    def fake_named_window(name: str, flags: int = cv2.WINDOW_AUTOSIZE) -> None:
        window.named.append((name, flags))
        window.events.append("named")

    def fake_imshow(name: str, image: np.ndarray) -> None:
        window.events.append("shown")
        window.shown.append(image.copy())
        window.drawn.append(list(current))
        current.clear()

    def fake_wait_key(delay: int) -> int:
        keys["count"] += 1
        return ord("q") if keys["count"] >= quit_after else -1

    def fake_destroy_all_windows() -> None:
        window.destroyed += 1

    monkeypatch.setattr(cv2, "putText", recording_put_text)
    monkeypatch.setattr(cv2, "namedWindow", fake_named_window)
    monkeypatch.setattr(cv2, "imshow", fake_imshow)
    monkeypatch.setattr(cv2, "waitKey", fake_wait_key)
    monkeypatch.setattr(cv2, "destroyAllWindows", fake_destroy_all_windows)
    return window


def _quiet_lock(device: str) -> str:
    """A no-op exposure lock for tests that are not about exposure."""
    return "auto_exposure: 1"


def _quiet_restore(device: str) -> str:
    """A no-op exposure restore for tests that are not about exposure."""
    return "auto_exposure: 3"


def _run(**kwargs: Any) -> int:
    """Call the viewer with the no-op exposure helpers unless a test passes its own.

    Every viewer test goes through here (or passes its own fakes): calling
    `live.run` directly would use the real exposure helpers and reach the camera.
    """
    kwargs.setdefault("lock", _quiet_lock)
    kwargs.setdefault("restore", _quiet_restore)
    return live.run(**kwargs)


def _integration_frames() -> list[np.ndarray]:
    return [empty_room()] * 3 + [empty_room()] * 2 + [with_person()] * 4


def black_room() -> np.ndarray:
    """A uniformly black scene, so the caption's pixels sit on black in both
    the expected frame and the composed one."""
    return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)


def person_on_black() -> np.ndarray:
    """The same asymmetric blob as `with_person`, on the black scene."""
    frame = black_room()
    frame[80:260, 95:145] = FIGURE_VALUE
    frame[55:85, 105:135] = FIGURE_VALUE
    frame[110:150, 55:95] = FIGURE_VALUE
    return frame


def _expected_model_input() -> Tensor:
    """The tensor the unflipped person frame must produce."""
    silhouette = extract(learned_background().foreground(with_person()))
    assert silhouette is not None
    return preprocess(canonical_mask(silhouette)).unsqueeze(0)


def test_run_opens_a_resizable_window_before_the_first_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """The window is created once, as a normal (resizable) window, before anything is shown into it."""
    frames = _integration_frames()
    _install_camera(monkeypatch, frames)
    window = _install_window(monkeypatch, quit_after=len(frames))

    _run(device="/dev/fake", settle=3, mirror=True)

    assert window.named == [(live.WINDOW, cv2.WINDOW_NORMAL)]
    assert window.events[0] == "named"
    assert window.events.count("named") == 1


def test_run_labels_the_preview_with_a_fake_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop composes the label after the flip and still exits cleanly."""
    frames = _integration_frames()
    cameras = _install_camera(monkeypatch, frames)
    window = _install_window(monkeypatch, quit_after=len(frames))
    model = RecordingModel([0.0, 0.0, 8.0, 0.0])

    result = _run(device="/dev/fake", settle=3, mirror=True, model=model, smooth=2)

    assert result == 0
    assert len(cameras) == 1
    camera = cameras[0]
    assert camera.entered
    assert camera.exited
    assert window.destroyed == 1

    shown = window.shown
    drawn = window.drawn
    assert len(shown) == len(frames)
    # Calibration shows one frame; steady state shows camera beside mask.
    assert shown[0].shape == (HEIGHT, WIDTH, 3)
    assert shown[3].shape == (HEIGHT, WIDTH * 2, 3)

    # Calibration and the steady frames with nobody in them carry the caption
    # but no pose: a label from before the player entered must not appear.
    assert live.CAPTION in drawn[0]
    assert live.CAPTION in drawn[4]
    assert not any(text.startswith(POSES[0]) for text in drawn[4])
    assert not any(text.startswith(POSES[1]) for text in drawn[4])
    assert not any(text.startswith(POSES[2]) for text in drawn[4])
    assert not any(text.startswith(POSES[3]) for text in drawn[4])

    # With the player in frame the pose and its whole-percent confidence show.
    later = [text for frame_text in drawn for text in frame_text]
    assert any(text.startswith(POSES[2]) and text.endswith("%") for text in later)
    assert live.CAPTION in later

    # The model saw the unflipped figure, and the caption came with the label.
    assert len(model.inputs) == 4
    assert torch.equal(model.inputs[-1], _expected_model_input())


def test_run_draws_the_label_after_the_mirror_flip(monkeypatch: pytest.MonkeyPatch) -> None:
    """The composed left half must carry unmirrored text, pixel for pixel.

    The string-recording tests above cannot see orientation: putText writes the
    same pixels whichever side of the flip it happens on. This one reads the
    array `imshow` received and compares the caption's pixels with the same
    caption drawn on an unflipped black frame.
    """
    frames = [black_room()] * 3 + [person_on_black()] * 3
    _install_camera(monkeypatch, frames)
    window = _install_window(monkeypatch, quit_after=len(frames))
    model = RecordingModel([0.0, 0.0, 8.0, 0.0])

    assert _run(device="/dev/fake", settle=3, mirror=True, model=model, smooth=1) == 0

    # The left half of the composed view is the camera side; the right half is
    # the mask, which never carries text.
    composed = window.shown[3][:, :WIDTH]

    # The caption alone, at the same baseline draw_label uses when a prediction
    # is present: the caption is the last row, so it sits at the bottom edge.
    expected = black_room()
    live.draw_label(expected, live.decide_label(None, False, live.DEFAULT_MIN_CONFIDENCE))
    painted = expected.any(axis=2)
    assert painted.sum() > 0

    assert np.array_equal(composed[painted], expected[painted])

    # A mirrored caption would satisfy the comparison only if the two variants
    # were identical, which the asymmetric text rules out.
    mirrored = cv2.flip(expected, 1)
    assert not np.array_equal(mirrored, expected)
    mirrored_painted = mirrored.any(axis=2)
    assert not np.array_equal(composed[mirrored_painted], mirrored[mirrored_painted])


def test_run_without_model_draws_no_label_or_caption(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without --model the preview is exactly the old one."""
    frames = _integration_frames()
    _install_camera(monkeypatch, frames)
    window = _install_window(monkeypatch, quit_after=len(frames))

    result = _run(device="/dev/fake", settle=3, mirror=False)

    assert result == 0
    texts = [text for frame_text in window.drawn for text in frame_text]
    assert live.CAPTION not in texts
    assert not any(text.startswith(pose) for text in texts for pose in POSES)
    assert any(text.startswith("delivered") for text in texts)


def _forbid_viewer(*args: Any, **kwargs: Any) -> int:
    """A viewer that must never run: the tested path exits before it."""
    del args, kwargs
    raise AssertionError("the viewer must not be started")


def _forbid_camera(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("the camera must not be constructed")

    monkeypatch.setattr(live, "Camera", fail)


def test_main_refuses_a_missing_run_folder(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _forbid_camera(monkeypatch)

    assert live.main(["--model", "/nonexistent/run"], run_viewer=_forbid_viewer) == 2

    errors = capsys.readouterr().err.strip().splitlines()
    assert len(errors) == 1


def test_main_refuses_an_invalid_run_folder(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    _forbid_camera(monkeypatch)
    (tmp_path / "run.json").write_text("{}")
    (tmp_path / "model.pt").write_bytes(b"not weights")

    assert live.main(["--model", str(tmp_path)], run_viewer=_forbid_viewer) == 2

    errors = capsys.readouterr().err.strip().splitlines()
    assert len(errors) == 1


def test_main_refuses_a_zero_smoothing_window(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _forbid_camera(monkeypatch)

    assert live.main(["--smooth", "0"], run_viewer=_forbid_viewer) == 2

    errors = capsys.readouterr().err.strip().splitlines()
    assert len(errors) == 1


# A run record the loader accepts, so each corrupt or unreadable weights case is
# the only reason a load can fail.
_VALID_RECORD = {"recipe": {"unfreeze_blocks": 0}, "test": {"classes": list(POSES)}}


@pytest.fixture(scope="module")
def unreadable_weights(tmp_path_factory) -> dict[str, bytes]:
    """Bytes for each way a `model.pt` can be present but unusable."""
    torch.set_num_threads(2)
    state = build_model(0, pretrained=False).state_dict()
    saved = tmp_path_factory.mktemp("weights") / "model.pt"
    torch.save(state, saved)
    data = saved.read_bytes()

    # A valid state dict whose head is the wrong width: the file loads, then
    # load_state_dict rejects the shapes.
    wrong = dict(state)
    wrong["classifier.3.weight"] = wrong["classifier.3.weight"][:2]
    wrong["classifier.3.bias"] = wrong["classifier.3.bias"][:2]
    wrong_path = saved.with_name("wrong.pt")
    torch.save(wrong, wrong_path)

    return {
        "garbage": b"PK\x03\x04garbage",
        "empty": b"",
        "truncated": data[: len(data) // 2],
        "wrong_shapes": wrong_path.read_bytes(),
    }


@pytest.mark.parametrize("case", ["garbage", "empty", "truncated", "wrong_shapes"])
def test_main_reports_an_unusable_weights_file_in_one_line(
    case: str,
    unreadable_weights: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path,
) -> None:
    """A bad model.pt exits 2 with one line and never opens the camera."""
    _forbid_camera(monkeypatch)
    (tmp_path / "run.json").write_text(json.dumps(_VALID_RECORD))
    (tmp_path / "model.pt").write_bytes(unreadable_weights[case])

    assert live.main(["--model", str(tmp_path)], run_viewer=_forbid_viewer) == 2

    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 1
    assert errors[0].startswith("cannot load the model: ")
    assert errors[0].removeprefix("cannot load the model: ").strip()


def test_main_reports_missing_training_dependencies_in_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without torch, the label is unavailable and the run says how to fix it."""
    _forbid_camera(monkeypatch)
    monkeypatch.setitem(sys.modules, "totbb.inference.predict", None)

    assert live.main(["--model", "/some/run"], run_viewer=_forbid_viewer) == 2

    errors = capsys.readouterr().err.splitlines()
    assert len(errors) == 1
    assert "uv sync --group train" in errors[0]


def test_main_passes_the_documented_smoothing_window_to_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default is 5, and --smooth overrides it."""
    calls: list[dict[str, Any]] = []

    def record(**kwargs: Any) -> int:
        calls.append(kwargs)
        return 0

    monkeypatch.setattr(predict_module, "load_model", lambda path: object())

    assert live.DEFAULT_SMOOTH == 5

    assert live.main(["--model", "/some/run"], run_viewer=record) == 0
    assert calls[-1]["smooth"] == 5

    assert live.main(["--model", "/some/run", "--smooth", "3"], run_viewer=record) == 0
    assert calls[-1]["smooth"] == 3


# ---------------------------------------------------------------------------
# Per-frame log
# ---------------------------------------------------------------------------


class FailingCamera(FakeCamera):
    """A fake camera that dies after a fixed number of frames."""

    def __init__(self, device: str, frames: list[np.ndarray], fail_after: int) -> None:
        super().__init__(device, frames)
        self.fail_after = fail_after

    def read(self) -> np.ndarray:
        if self.index >= self.fail_after:
            raise RuntimeError("the camera stopped")
        return super().read()


def _log_rows(path: Path) -> list[list[str]]:
    """Read a written log back, with the builtin open so a recording patch is not disturbed."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def _record_path_opens(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Record every Path.open handle, so a test can assert it was closed."""
    opened: list[Any] = []
    real_open = Path.open

    def recording_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        handle = real_open(self, *args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", recording_open)
    return opened


def _stable_drawn(window: Window) -> list[list[str]]:
    """The drawn text minus the two lines whose numbers depend on elapsed time."""
    return [[text for text in frame if not text.startswith(("delivered", "process"))] for frame in window.drawn]


def _forbid_camera_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("the camera must not be constructed")

    monkeypatch.setattr(live, "Camera", fail)


def test_log_header_lists_the_columns_with_the_pose_names(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The header is the documented order and the pose names come from POSES."""
    frames = _integration_frames()
    _install_camera(monkeypatch, frames)
    _install_window(monkeypatch, quit_after=len(frames))
    opened = _record_path_opens(monkeypatch)
    log = tmp_path / "frames.csv"

    model = RecordingModel([0.0, 0.0, 8.0, 0.0])
    assert _run(device="/dev/fake", settle=3, mirror=True, model=model, smooth=2, log=log) == 0

    rows = _log_rows(log)
    assert rows[0] == ["frame", "seconds", "silhouette", "pose", "probability", *POSES, "status"]

    # The log is closed when run returns, not when the garbage collector gets to it.
    assert len(opened) == 1
    assert opened[0].closed


def test_run_logs_one_row_per_post_calibration_frame(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Nine frames, three of them calibration, leave six rows; only the player rows carry a label."""
    frames = _integration_frames()
    _install_camera(monkeypatch, frames)
    _install_window(monkeypatch, quit_after=len(frames))
    log = tmp_path / "frames.csv"
    model = RecordingModel([0.0, 0.0, 8.0, 0.0])

    assert _run(device="/dev/fake", settle=3, mirror=True, model=model, smooth=2, log=log) == 0

    body = _log_rows(log)[1:]
    assert len(body) == 6

    for row in body[:2]:
        assert row[2] == "0"
        assert row[3] == ""
        assert row[4] == ""
        assert row[5:9] == ["", "", "", ""]
        assert row[9] == "none"

    for row in body[2:]:
        assert row[2] == "1"
        assert row[3] == POSES[2]
        assert row[4] != ""
        assert all(cell != "" for cell in row[5:9])
        assert row[9] == "labelled"

    # Frames are counted from zero over the logged frames only, and the clock
    # starts at zero and never goes backwards.
    assert [int(row[0]) for row in body] == list(range(6))
    seconds = [float(row[1]) for row in body]
    assert seconds[0] == 0.0
    assert seconds == sorted(seconds)

    # One model call per frame that had a player: the log must not score twice.
    assert len(model.inputs) == 4


class DrawnScreen:
    """A preview screen that records what was shown and quits on its own."""

    def __init__(self, quit_after: int) -> None:
        self.quit_after = quit_after
        self.keys = 0
        self.shown: list[np.ndarray] = []
        self.opened = 0
        self.closed = 0

    def open(self) -> None:
        self.opened += 1

    def show(self, image: np.ndarray) -> None:
        self.shown.append(image.copy())

    def key(self) -> int:
        self.keys += 1
        return ord("q") if self.keys >= self.quit_after else 255

    def close(self) -> None:
        self.closed += 1


def test_run_logs_a_cut_off_frame_and_draws_the_warning(tmp_path: Path) -> None:
    """A body at the frame edge is logged as cut off, with no pose and the warning drawn."""
    at_edge = empty_room()
    at_edge[80:300, 0:60] = FIGURE_VALUE
    frames = [empty_room()] * 3 + [with_person(), at_edge]
    camera = FakeCamera("/dev/fake", frames)
    screen = DrawnScreen(quit_after=len(frames))
    log = tmp_path / "frames.csv"

    result = _run(
        device="/dev/fake",
        settle=3,
        mirror=False,
        model=RecordingModel([0.0, 0.0, 8.0, 0.0]),
        smooth=1,
        log=log,
        lock_exposure_enabled=False,
        open_camera=lambda device: camera,
        window=screen,
    )

    assert result == 0
    assert camera.entered
    assert camera.exited
    assert screen.opened == 1
    assert screen.closed == 1

    body = _log_rows(log)[1:]
    assert len(body) == 2
    assert body[0][2] == "1"
    assert body[0][3] == POSES[2]
    assert body[0][9] == "labelled"

    cut_off = body[1]
    assert cut_off[2] == "1"
    assert cut_off[3] == ""
    assert cut_off[4] == ""
    assert all(cell != "" for cell in cut_off[5:9])
    assert cut_off[9] == "cut_off"

    # The operator saw the warning where the first label row sits: one row above
    # the caption, which is the last row.
    expected = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    live.draw_text(expected, "step back, body cut off", (10, HEIGHT - 20 - 26), live.CALIBRATING_COLOUR)
    painted = np.all(expected == live.CALIBRATING_COLOUR, axis=2)
    assert painted.sum() > 0
    shown = screen.shown[-1][:, :WIDTH]
    assert np.all(shown[painted] == live.CALIBRATING_COLOUR)


def test_log_matches_what_the_window_drew(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The logged label is the drawn one, and the four columns are in POSES order."""
    frames = _integration_frames()
    _install_camera(monkeypatch, frames)
    window = _install_window(monkeypatch, quit_after=len(frames))
    log = tmp_path / "frames.csv"
    # Distinct logits make the four probabilities strictly ordered, so a swapped
    # column changes the order the test reads back.
    model = RecordingModel([4.0, 2.0, 0.0, -2.0])

    assert _run(device="/dev/fake", settle=3, mirror=True, model=model, smooth=2, log=log) == 0

    body = _log_rows(log)[1:]
    steady_drawn = window.drawn[3:]
    assert len(steady_drawn) == len(body)

    for row, drawn in zip(body, steady_drawn, strict=True):
        # draw_label writes each row several times: a black ring, then the fill.
        labels = list(dict.fromkeys(text for text in drawn if text.endswith("%")))
        if row[3] == "":
            assert labels == []
            continue
        assert len(labels) == 1
        pose_text, percent_text = labels[0].rsplit("  ", 1)
        assert pose_text == row[3]
        assert percent_text == f"{float(row[4]) * 100:.0f}%"

        probabilities = [float(cell) for cell in row[5:9]]
        assert row[9] in {"none", "cut_off", "unsure", "labelled"}
        assert sum(probabilities) == pytest.approx(1.0, abs=1e-5)
        assert probabilities == sorted(probabilities, reverse=True)
        # The probability column is the probability of the pose column.
        assert probabilities[POSES.index(row[3])] == pytest.approx(float(row[4]), abs=1e-6)


def test_run_closes_the_log_when_the_camera_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A camera read that raises mid-run still closes the file on the way out."""
    frames = _integration_frames()
    cameras: list[FailingCamera] = []

    def factory(device: str) -> FailingCamera:
        camera = FailingCamera(device, frames, fail_after=5)
        cameras.append(camera)
        return camera

    monkeypatch.setattr(live, "Camera", factory)
    _install_window(monkeypatch, quit_after=100)
    opened = _record_path_opens(monkeypatch)
    log = tmp_path / "frames.csv"

    with pytest.raises(RuntimeError):
        _run(
            device="/dev/fake",
            settle=3,
            mirror=True,
            model=RecordingModel([0.0, 0.0, 8.0, 0.0]),
            smooth=1,
            log=log,
        )

    assert len(cameras) == 1
    assert cameras[0].exited
    assert len(opened) == 1
    assert opened[0].closed


class ReadingCamera(FakeCamera):
    """A fake camera that, when it dies, reads the log through a second handle."""

    def __init__(self, device: str, frames: list[np.ndarray], fail_after: int, log: Path, seen: list[bytes]) -> None:
        super().__init__(device, frames)
        self.fail_after = fail_after
        self.log = log
        self.seen = seen

    def read(self) -> np.ndarray:
        if self.index >= self.fail_after:
            self.seen.append(self.log.read_bytes())
            raise RuntimeError("the camera stopped")
        return super().read()


def test_each_logged_row_is_flushed_while_the_run_is_alive(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The file is readable through a second handle before the run has finished."""
    frames = _integration_frames()
    log = tmp_path / "frames.csv"
    seen: list[bytes] = []
    cameras: list[ReadingCamera] = []

    def factory(device: str) -> ReadingCamera:
        camera = ReadingCamera(device, frames, fail_after=7, log=log, seen=seen)
        cameras.append(camera)
        return camera

    monkeypatch.setattr(live, "Camera", factory)
    _install_window(monkeypatch, quit_after=100)

    with pytest.raises(RuntimeError):
        _run(device="/dev/fake", settle=3, mirror=True, log=log)

    assert len(cameras) == 1
    final = log.read_bytes()
    assert seen == [final], "the rows were still buffered when the camera failed"
    rows = list(csv.reader(io.StringIO(final.decode("utf-8"))))
    assert len(rows) == 5  # the header plus the four frames logged before the failure
    assert rows[0] == ["frame", "seconds", "silhouette", "pose", "probability", *POSES, "status"]


def test_main_refuses_log_without_a_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """--log alone is unusable: one line, exit 2, nothing started and no file created."""
    _forbid_camera(monkeypatch)
    log = tmp_path / "frames.csv"

    assert live.main(["--log", str(log)], run_viewer=_forbid_viewer) == 2

    errors = capsys.readouterr().err.strip().splitlines()
    assert len(errors) == 1
    assert not log.exists()


def test_main_refuses_an_existing_log(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """An existing file is never overwritten, and its bytes are untouched."""
    _forbid_camera_construction(monkeypatch)
    monkeypatch.setattr(predict_module, "load_model", lambda path: object())
    log = tmp_path / "frames.csv"
    log.write_bytes(b"already here\n")

    assert live.main(["--model", "/some/run", "--log", str(log)], run_viewer=_run) == 2

    errors = capsys.readouterr().err.strip().splitlines()
    assert errors == [f"cannot write the log: {log} already exists"]
    assert log.read_bytes() == b"already here\n"


def test_main_refuses_a_log_in_a_missing_folder(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A missing parent is one line and no camera; no folder is created on the way."""
    _forbid_camera_construction(monkeypatch)
    monkeypatch.setattr(predict_module, "load_model", lambda path: object())
    log = tmp_path / "missing" / "frames.csv"

    assert live.main(["--model", "/some/run", "--log", str(log)], run_viewer=_run) == 2

    errors = capsys.readouterr().err.strip().splitlines()
    assert len(errors) == 1
    assert errors[0].startswith("cannot write the log: ")
    assert not log.exists()
    assert not log.parent.exists()


def test_run_without_log_creates_no_file_and_draws_the_same_frames(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The default path is the old behaviour: no file, same view."""
    frames = _integration_frames()

    _install_camera(monkeypatch, frames)
    first = _install_window(monkeypatch, quit_after=len(frames))
    assert _run(device="/dev/fake", settle=3, mirror=True, model=RecordingModel([0.0, 0.0, 8.0, 0.0]), smooth=2) == 0
    assert list(tmp_path.iterdir()) == []

    _install_camera(monkeypatch, frames)
    second = _install_window(monkeypatch, quit_after=len(frames))
    assert (
        _run(
            device="/dev/fake",
            settle=3,
            mirror=True,
            model=RecordingModel([0.0, 0.0, 8.0, 0.0]),
            smooth=2,
            log=None,
        )
        == 0
    )

    assert _stable_drawn(first) == _stable_drawn(second)


# ---------------------------------------------------------------------------
# Exposure
# ---------------------------------------------------------------------------


@dataclass
class ExposureCalls:
    """Recording exposure helpers, with the camera read count at each call."""

    cameras: list[FakeCamera]
    lock_error: RuntimeError | None = None
    restore_error: RuntimeError | None = None
    locked: list[str] = field(default_factory=list)
    restored: list[str] = field(default_factory=list)
    reads_at_lock: list[int] = field(default_factory=list)
    reads_at_restore: list[int] = field(default_factory=list)

    def reads(self) -> int:
        return self.cameras[0].index if self.cameras else -1

    def lock(self, device: str) -> str:
        self.locked.append(device)
        self.reads_at_lock.append(self.reads())
        if self.lock_error is not None:
            raise self.lock_error
        return "auto_exposure: 1"

    def restore(self, device: str) -> str:
        self.restored.append(device)
        self.reads_at_restore.append(self.reads())
        if self.restore_error is not None:
            raise self.restore_error
        return "auto_exposure: 3"

    def viewer(self, **kwargs: Any) -> int:
        """The real viewer with these recording helpers passed in explicitly."""
        return _run(lock=self.lock, restore=self.restore, **kwargs)


def test_run_defaults_to_the_capture_exposure_helpers() -> None:
    """The defaults are the real helpers, so a test must pass fakes deliberately (see `_run`)."""
    parameters = inspect.signature(live.run).parameters
    assert parameters["lock"].default is capture.lock_exposure
    assert parameters["restore"].default is capture.restore_auto_exposure


def test_run_locks_the_exposure_before_the_first_frame_and_restores_after_quit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run locks before reading and restores once on the way out."""
    frames = _integration_frames()
    cameras = _install_camera(monkeypatch, frames)
    _install_window(monkeypatch, quit_after=len(frames))
    calls = ExposureCalls(cameras)

    assert _run(lock=calls.lock, restore=calls.restore, device="/dev/fake", settle=3, mirror=True) == 0

    assert calls.locked == ["/dev/fake"]
    assert calls.restored == ["/dev/fake"]
    assert calls.reads_at_lock == [0]
    assert calls.reads_at_restore == [len(frames)]
    assert capsys.readouterr().out.splitlines()[0] == "exposure: auto_exposure: 1"


def test_run_restores_auto_exposure_when_the_loop_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A camera read that raises still restores the exposure, and the error escapes."""
    frames = _integration_frames()
    cameras: list[FakeCamera] = []

    def factory(device: str) -> FailingCamera:
        camera = FailingCamera(device, frames, fail_after=5)
        cameras.append(camera)
        return camera

    monkeypatch.setattr(live, "Camera", factory)
    _install_window(monkeypatch, quit_after=100)
    calls = ExposureCalls(cameras)

    with pytest.raises(RuntimeError, match="the camera stopped"):
        _run(lock=calls.lock, restore=calls.restore, device="/dev/fake", settle=3, mirror=True)

    assert calls.locked == ["/dev/fake"]
    assert calls.restored == ["/dev/fake"]


def test_a_restore_failure_keeps_the_exit_code_and_reports_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Restoring is best effort: a failure is reported and the run still exits 0."""
    frames = _integration_frames()
    cameras = _install_camera(monkeypatch, frames)
    _install_window(monkeypatch, quit_after=len(frames))
    calls = ExposureCalls(cameras, restore_error=RuntimeError("the device vanished"))

    assert _run(lock=calls.lock, restore=calls.restore, device="/dev/fake", settle=3, mirror=True) == 0

    assert calls.restored == ["/dev/fake"]
    errors = capsys.readouterr().err.strip().splitlines()
    assert errors == ["could not restore auto exposure: the device vanished"]


def test_run_leaves_the_exposure_alone_when_the_lock_is_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """lock_exposure_enabled=False calls neither helper."""
    frames = _integration_frames()
    cameras = _install_camera(monkeypatch, frames)
    _install_window(monkeypatch, quit_after=len(frames))
    calls = ExposureCalls(cameras)

    assert (
        _run(
            lock=calls.lock,
            restore=calls.restore,
            device="/dev/fake",
            settle=3,
            mirror=True,
            lock_exposure_enabled=False,
        )
        == 0
    )

    assert calls.locked == []
    assert calls.restored == []


def test_main_auto_exposure_leaves_the_exposure_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """--auto-exposure runs the viewer without locking or restoring."""
    frames = _integration_frames()
    cameras = _install_camera(monkeypatch, frames)
    _install_window(monkeypatch, quit_after=len(frames))
    calls = ExposureCalls(cameras)

    assert live.main(["--device", "/dev/fake", "--settle", "3", "--auto-exposure"], run_viewer=calls.viewer) == 0

    assert calls.locked == []
    assert calls.restored == []


def test_main_locks_the_exposure_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the flag, main passes the lock through to the run."""
    frames = _integration_frames()
    cameras = _install_camera(monkeypatch, frames)
    _install_window(monkeypatch, quit_after=len(frames))
    calls = ExposureCalls(cameras)

    assert live.main(["--device", "/dev/fake", "--settle", "3"], run_viewer=calls.viewer) == 0

    assert calls.locked == ["/dev/fake"]
    assert calls.restored == ["/dev/fake"]


def test_a_lock_failure_stops_before_any_frame(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A refused lock is one line, exit 2, and the camera closes without a frame."""
    frames = _integration_frames()
    cameras = _install_camera(monkeypatch, frames)
    window = _install_window(monkeypatch, quit_after=1)
    calls = ExposureCalls(
        cameras,
        lock_error=RuntimeError("could not switch /dev/fake to manual exposure: VIDIOC_S_CTRL: invalid\nmore detail"),
    )

    assert _run(lock=calls.lock, restore=calls.restore, device="/dev/fake", settle=3, mirror=True) == 2

    errors = capsys.readouterr().err.strip().splitlines()
    assert errors == [
        "cannot lock the camera exposure: could not switch /dev/fake to manual exposure: "
        "VIDIOC_S_CTRL: invalid; use --auto-exposure to run without the lock"
    ]
    assert cameras[0].entered
    assert cameras[0].exited
    assert cameras[0].index == 0
    assert window.named == []
    assert window.shown == []
    assert calls.restored == []
