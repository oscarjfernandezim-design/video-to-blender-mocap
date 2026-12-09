import json
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import mediapipe as mp

def _serialize_landmarks(
    Landmarklist: list[Any],
    x_scale: float = 1.0,
    x_offset: float = 0.0,
) -> list[dict[str, float]]:
    """
    Serializes a list of landmarks into a list of dictionaries.

    Args:
        Landmarklist (list[Any]): A list of landmark objects.
        x_scale (float): Scale factor for the x-coordinate.
        x_offset (float): Offset for the x-coordinate.

    Returns:
        list[dict[str, float]]: A list of dictionaries containing the serialized landmarks.
    """
    return [
        {
            "x": float(lm.x * x_scale + x_offset),
            "y": float(lm.y),
            "z": float(lm.z),
            "visibility": float(lm.visibility if lm.visibility is not None else 0.0),
        }
        for lm in Landmarklist
    ]
    

def detect_pose_in_frame(
    frame: np.ndarray,
    model_path: str | Path = "models\\pose_landmarker_full.task",
    min_detection_confidence: float = 0.5,
) -> list[dict[str, float]]:
    """
    Detects pose landmarks in a single frame using MediaPipe.

    Args:
        frame (np.array): The input image frame in BGR format.
        model_path (str | Path): Path to the MediaPipe pose model.
        min_detection_confidence (float): Minimum confidence value for pose detection.

    Returns:
        list[dict[str, float]]: A list of dictionaries containing the detected pose landmarks.
    """
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Input frame must be a valid numpy array.")
    
    # Convert the frame from BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_file)),
        running_mode=VisionRunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=min_detection_confidence,
        )
    
    with PoseLandmarker.create_from_options(options) as pose_landmarker:
        result = pose_landmarker.detect(mp_image)
        
    if not result.pose_landmarks:
        return []
    
    return _serialize_landmarks(result.pose_landmarks[0])
  
def process_video_pose(
    video_path: str | Path,
    model_path: str | Path = "models\\pose_landmarker_full.task",
    view: Literal["full", "left", "right"] = "right",
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5
) -> dict[str, Any]:
    """
    Processes a video file to detect pose landmarks in each frame.

    Args:
        video_path (str | Path): Path to the input video file.
        model_path (str | Path): Path to the MediaPipe pose model.
        view (Literal["full", "left", "right"]): The view to process.
        min_detection_confidence (float): Minimum confidence value for pose detection.
        min_tracking_confidence (float): Minimum confidence value for pose tracking.

    Returns:
        dict[str, Any]: A dictionary containing video metadata and detected pose landmarks for each frame.
    """
    if view not in ["full", "left", "right"]:
        raise ValueError("Invalid view. Must be one of 'full', 'left', or 'right'.")
    
    video_file = Path(video_path)
    if not video_file.is_file():
        raise FileNotFoundError(f"Video file not found: {video_file}")
    
    model_file = Path(model_path)
    if not model_file.is_file():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    
    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_file}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if fps <= 0:
        cap.release()
        raise ValueError("Invalid FPS value. Cannot process video.")
    
    half_width = width // 2
    if  view == "left":
        x_scale, x_offset = half_width / width, 0.0
    elif view == "right":
        x_scale, x_offset = (width - half_width) / width, half_width / width
    else:  # view == "full"
        x_scale, x_offset = 1.0, 0.0
        
    baseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode
    
    options = PoseLandmarkerOptions(
        base_options=baseOptions(model_asset_path=str(model_file)),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    
    frames_data: list[dict[str, Any]] = []
    frame_index = 0
    last_timestamp_ms = -1
    
    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if view == "left":
                    roi = frame[:, :half_width]
                elif view == "right":
                    roi = frame[:, half_width:]
                else:  # view == "full"
                    roi = frame
                
                frame_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)              
                
                timestamp_ms = int((frame_index / fps) * 1000)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms
                
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                
                if result.pose_landmarks:
                    landmarks = _serialize_landmarks(
                        result.pose_landmarks[0], x_scale=x_scale, x_offset=x_offset
                    )
                    
                    world_landmarks = (
                        _serialize_landmarks(result.pose_world_landmarks[0])
                        if result.pose_world_landmarks
                        else []
                    )
                    detected = True
                else:
                    landmarks = []
                    world_landmarks = []
                    detected = False
                
                frames_data.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_ms": timestamp_ms,
                        "landmarks": landmarks,
                        "world_landmarks": world_landmarks,
                        "detected": detected,
                    })
                frame_index += 1
    finally:
        cap.release()
    
    return {
        "video_path": str(video_file),
        "view": view,
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": len(frames_data),
        "frames": frames_data,
    }
    
POSE_CONNECTIONS = [
    # Face connections
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Torso connections
    (11, 12), (11, 23), (12, 24), (23, 24), 
    # Left arm connections
    (11, 13), (13, 15), (15, 17), (17, 19), (19,15), (15, 21), 
    # Right arm connections
    (12, 14), (14, 16), (16, 18), (18, 20), (20, 16), (16, 22),
    # Left leg connections
    (23, 25), (25, 27), (27, 29), (29, 31), (31, 27),
    # Right leg connections
    (24, 26), (26, 28), (28, 30), (30, 32), (32, 28)   
]

def draw_pose_landmarks(
    frame: np.ndarray,
    landmarks: list[dict[str, float]],
    min_visibility: float = 0.5,
) -> np.ndarray:
    """Draw pose landmarks on the frame."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Input frame must be a valid numpy array.")
    
    annotated_frame = frame.copy()
    if not landmarks:
        return annotated_frame
    
    height, width = annotated_frame.shape[:2]
    pixelpoints: dict[int, tuple[int, int]] = {}
    
    for idx, lm in enumerate(landmarks):
        if lm.get("visibility", 0.0) >= min_visibility:
            px = int(round(lm["x"] * width))
            py = int(round(lm["y"] * height))
            pixelpoints[idx] = (px, py)
            
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx in pixelpoints and end_idx in pixelpoints:
            if start_idx > 10 and end_idx > 10 and start_idx % 2 == 1 and end_idx % 2 == 1:
                color = (255, 200, 0) # Cyan for left side
            elif start_idx > 10 and end_idx > 10 and start_idx % 2 == 0 and end_idx % 2 == 0:
                color = (0, 200, 255) # Orange for right side
            else:
                color = (80, 220, 100) # Green for torso and face
            cv2.line(annotated_frame, pixelpoints[start_idx], pixelpoints[end_idx], color, 2, cv2.LINE_AA)
    
    for idx, (px, py) in pixelpoints.items():
        cv2.circle(annotated_frame, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(annotated_frame, (px, py), 2, (30, 30, 220), -1, cv2.LINE_AA)
    
    return annotated_frame

def draw_pose_landmarks_on_video(
    pose_data: dict[str, Any] | list[dict[str, Any]],
    output_video_path: str | Path = "results/walk_cycle_pose.mp4",
    min_visibility: float = 0.5,
) -> Path:
    """Genera un video dibujando uno o varios conjuntos de poses sincronizados."""
    pose_datasets = [pose_data] if isinstance(pose_data, dict) else pose_data
    if not pose_datasets:
        raise ValueError("At least one pose_data dictionary must be provided.")

    primary = pose_datasets[0]
    video_file = Path(primary["video_path"])
    if not video_file.is_file():
        raise FileNotFoundError(f"Video file not found: {video_file}")

    output_file = Path(output_video_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {video_file}")

    fps = float(primary["fps"])
    width = int(primary["width"])
    height = int(primary["height"])

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_file), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise IOError(f"Cannot open video writer for file: {output_file}")

    frame_index = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated = frame.copy()
            statuses: list[str] = []
            any_detected = False

            for dataset in pose_datasets:
                frames_records = dataset["frames"]
                view_label = dataset.get("view", "full")
                if frame_index < len(frames_records):
                    record = frames_records[frame_index]
                    annotated = draw_pose_landmarks(
                        annotated, record["landmarks"], min_visibility=min_visibility
                    )
                    is_detected = bool(record["detected"])
                else:
                    is_detected = False

                any_detected = any_detected or is_detected
                statuses.append(f"{view_label}:{is_detected}")

            status_text = f"Frame: {frame_index} | " + " | ".join(statuses)
            cv2.putText(
                annotated,
                status_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (40, 40, 40) if any_detected else (0, 0, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(annotated)
            frame_index += 1
    finally:
        cap.release()
        writer.release()

    return output_file


def save_pose_data(pose_data: dict[str, Any], output_path: str | Path) -> Path:
    """Serializa y guarda los landmarks estructurados de un video en formato JSON."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(pose_data, f, indent=2)
    return out_file


def load_pose_data(input_path: str | Path) -> dict[str, Any]:
    """Carga un archivo JSON de landmarks previamente guardado."""
    in_file = Path(input_path)
    if not in_file.is_file():
        raise FileNotFoundError(f"Pose data file not found: {in_file}")
    with in_file.open("r", encoding="utf-8") as f:
        return json.load(f)