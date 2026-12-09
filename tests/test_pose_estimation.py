from types import SimpleNamespace
import cv2
import numpy as np
import pytest

from src.video_to_blender_mocap.pose_estimation import (
    _serialize_landmarks,
    detect_pose_in_frame,
    draw_pose_landmarks,
    draw_pose_landmarks_on_video,
    load_pose_data,
    process_video_pose,
    save_pose_data,
)


def _make_fake_landmarks(count: int = 33, visibility: float = 0.9) -> list[dict[str, float]]:
    return [
        {"x": 0.2 + (i % 5) * 0.1, "y": 0.1 + (i // 5) * 0.1, "z": 0.0, "visibility": visibility}
        for i in range(count)
    ]


def test_serialize_landmarks_applies_view_scale_and_offset():
    raw = [SimpleNamespace(x=0.5, y=0.25, z=-0.1, visibility=0.95)]
    # Simula vista derecha (mitad derecha de un frame)
    serialized = _serialize_landmarks(raw, x_scale=0.5, x_offset=0.5)

    assert len(serialized) == 1
    assert serialized[0]["x"] == pytest.approx(0.75)
    assert serialized[0]["y"] == pytest.approx(0.25)
    assert serialized[0]["z"] == pytest.approx(-0.1)
    assert serialized[0]["visibility"] == pytest.approx(0.95)


def test_detect_pose_in_frame_validations(tmp_path):
    dummy_model = tmp_path / "model.task"
    dummy_model.write_bytes(b"fake")

    with pytest.raises(FileNotFoundError):
        detect_pose_in_frame(np.zeros((10, 10, 3), dtype=np.uint8), model_path=tmp_path / "missing.task")

    with pytest.raises(ValueError):
        detect_pose_in_frame(np.array([]), model_path=dummy_model)


def test_process_video_pose_validations(tmp_path):
    with pytest.raises(ValueError):
        process_video_pose("data/walk_cycle.mp4", view="top")  # type: ignore[arg-type]

    with pytest.raises(FileNotFoundError):
        process_video_pose(tmp_path / "missing.mp4")


def test_draw_pose_landmarks_does_not_mutate_and_respects_visibility():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    landmarks = _make_fake_landmarks(visibility=0.9)

    annotated = draw_pose_landmarks(frame, landmarks, min_visibility=0.5)
    assert np.array_equal(frame, np.zeros((100, 100, 3), dtype=np.uint8))
    assert np.any(annotated > 0)

    # Si la visibilidad es menor al umbral, no debe dibujar nada
    low_vis = _make_fake_landmarks(visibility=0.1)
    blank_annotated = draw_pose_landmarks(frame, low_vis, min_visibility=0.5)
    assert np.array_equal(blank_annotated, frame)


def test_save_and_load_pose_data_roundtrip(tmp_path):
    sample = {
        "video_path": "data/walk_cycle.mp4",
        "view": "right",
        "fps": 25.0,
        "width": 1280,
        "height": 720,
        "total_frames": 1,
        "frames": [{"frame_index": 0, "timestamp_ms": 0, "detected": True, "landmarks": [], "world_landmarks": []}],
    }
    json_path = tmp_path / "nested" / "pose.json"
    saved = save_pose_data(sample, json_path)
    loaded = load_pose_data(saved)

    assert loaded == sample

    with pytest.raises(FileNotFoundError):
        load_pose_data(tmp_path / "does_not_exist.json")


def test_draw_pose_landmarks_on_video_dual(tmp_path):
    video_path = tmp_path / "mini.mp4"
    width, height, fps = 160, 120, 25.0
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for _ in range(3):
        writer.write(np.full((height, width, 3), 255, dtype=np.uint8))
    writer.release()

    landmarks = _make_fake_landmarks(visibility=0.9)
    frames = [
        {"frame_index": i, "timestamp_ms": i * 40, "detected": True, "landmarks": landmarks, "world_landmarks": []}
        for i in range(3)
    ]
    side_data = {"video_path": str(video_path), "view": "left", "fps": fps, "width": width, "height": height, "total_frames": 3, "frames": frames}
    front_data = {"video_path": str(video_path), "view": "right", "fps": fps, "width": width, "height": height, "total_frames": 3, "frames": frames}

    out_video = tmp_path / "dual_out.mp4"
    result_path = draw_pose_landmarks_on_video([side_data, front_data], output_video_path=out_video)

    assert result_path.is_file()
    assert result_path.stat().st_size > 0