# Project RoboOrchard
#
# Copyright (c) 2026 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from foxglove_schemas_protobuf.CompressedImage_pb2 import CompressedImage
from google.protobuf.struct_pb2 import Struct
from mcap_protobuf.writer import Writer

from tools.mcap_to_video import export_video

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="video export requires ffmpeg and ffprobe",
)

_WIDTH = 240
_HEIGHT = 96
_START = 1_000_000_000
_CAMERA_COLOR = (30, 110, 180)


def _write_recording(
    path: Path, instructions: list[tuple[str, int, str]]
) -> None:
    frame = np.full((_HEIGHT, _WIDTH, 3), _CAMERA_COLOR, dtype=np.uint8)
    _, png = cv2.imencode(".png", frame)
    image = CompressedImage(data=png.tobytes(), format="png")
    with path.open("wb") as stream:
        writer = Writer(stream)
        for timestamp in (_START, _START + 100_000_000, _START + 200_000_000):
            writer.write_message("/camera/rgb", image, timestamp, timestamp)
        for topic, timestamp, text in instructions:
            message = Struct()
            message.update({"instruction": text, "task_progress": 0.5})
            writer.write_message(topic, message, timestamp, timestamp)
        writer.finish()


def _decode_frames(path: Path) -> list[np.ndarray]:
    frames = []
    capture = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    return frames


def _text_mask(frame: np.ndarray) -> np.ndarray:
    """Select bright caption pixels above the camera mosaic."""
    return (frame[:-_HEIGHT] > 160).all(axis=2)


def test_export_video_step_instructions_switch_at_recorded_frames(tmp_path):
    source = tmp_path / "record.mcap"
    _write_recording(
        source,
        [
            ("/instruction", _START, "This legacy track must be ignored."),
            ("/step_data", _START + 50_000_000, "Pick"),
            ("/step_data", _START + 100_000_000, "Release into the bowl"),
            ("/step_data", _START + 200_000_000, ""),
        ],
    )
    output, _ = export_video(source, tmp_path / "episode.mp4")
    frames = _decode_frames(output)
    counts = [int(_text_mask(frame).sum()) for frame in frames]

    assert (
        len(counts) == 7
        and counts[:2] == [0, 0]
        and 0 < counts[2] < min(counts[3:6])
        and counts[6] == 0
    ), counts


@pytest.mark.parametrize(
    ("topic", "timestamp"),
    [("/instruction", _START), ("/meta_data", _START + 300_000_000)],
    ids=["legacy-step", "terminal-metadata"],
)
def test_export_video_older_recording_displays_available_instruction(
    tmp_path, topic, timestamp
):
    source = tmp_path / "record.mcap"
    _write_recording(source, [(topic, timestamp, "Put the cube in the bowl")])
    output, _ = export_video(source, tmp_path / "episode.mp4")
    frames = _decode_frames(output)

    assert frames and all(_text_mask(frame).any() for frame in frames)


@pytest.mark.parametrize(
    "instruction",
    [
        "Pick up the red cube next to the bowl, then put it into the bowl "
        "and move the gripper away.",
        "a" * 80,
        "Pick the cube\n\nClose the drawer",
    ],
    ids=["words", "unbroken-token", "explicit-line-breaks"],
)
def test_export_video_long_instruction_wraps_above_camera(
    tmp_path, instruction
):
    source = tmp_path / "record.mcap"
    _write_recording(source, [("/step_data", _START, instruction)])
    output, _ = export_video(source, tmp_path / "episode.mp4")
    frame = _decode_frames(output)[0]
    occupied = _text_mask(frame).any(axis=1)
    text_rows = np.count_nonzero(occupied[1:] & ~occupied[:-1])
    camera_bottom = frame[-1, _WIDTH // 2]

    assert text_rows >= 2
    assert np.allclose(camera_bottom, _CAMERA_COLOR, atol=5)


def test_export_video_no_instruction_preserves_camera_dimensions(tmp_path):
    source = tmp_path / "record.mcap"
    _write_recording(source, [("/step_data", _START, "")])
    output, _ = export_video(source, tmp_path / "episode.mp4")

    assert _decode_frames(output)[0].shape == (_HEIGHT, _WIDTH, 3)


@pytest.mark.parametrize("original", ["", "Pick the cube"])
def test_export_video_updated_instruction_creates_new_preview(
    tmp_path, original
):
    source = tmp_path / "record.mcap"
    target = tmp_path / "episode.mp4"
    _write_recording(source, [("/step_data", _START, original)])
    first, _ = export_video(source, target)
    original_video = first.read_bytes()

    _write_recording(source, [("/step_data", _START, "Pick the bowl")])
    second, created = export_video(source, target)
    reused, created_again = export_video(source, target)

    assert (second != first, created, reused, created_again) == (
        True,
        True,
        second,
        False,
    )
    assert first.read_bytes() == original_video
