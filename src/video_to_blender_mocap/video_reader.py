import cv2
import os
import numpy as np

def get_video_info(video_path: str) -> dict:
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"the video path {video_path} does not exist")
    
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"the video path {video_path} is not a valid video file")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0.0
    
    finally:
        cap.release()
    
    return {
        "total_frames": total_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "duration": duration
    }

# 
def extract_single_frame(video_path: str, output_path: str) -> np.ndarray:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"the video path {video_path} does not exist")
    
    cap = cv2.VideoCapture(video_path)
    
    try:
        if not cap.isOpened():
            raise ValueError(f"the video path {video_path} is not a valid video file")
        
        ret, frame = cap.read()
        if not ret or frame is None:
            raise ValueError(f"Failed to read frame from video {video_path}")
        
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        if not cv2.imwrite(output_path, frame):
            raise IOError(f"Failed to write frame to {output_path}")
        
        
        return frame
    finally:
        cap.release()


def count_frames(video_path: str) -> int:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"the video path {video_path} does not exist")
    
    cap = cv2.VideoCapture(video_path)

    try:
        if not cap.isOpened():
            raise ValueError(f"the video path {video_path} is not a valid video file")
        
        frames_count = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frames_count += 1
        return frames_count
    finally:
        cap.release()
        
if __name__ == "__main__":
    video_path = "data\\walk_cycle.mp4"  # Replace with your video path
    output_path = "results\\frame_0.jpg"  # Replace with your desired output path
    video_info = get_video_info(video_path)
    print(f"Frames in video: {video_info['total_frames']}")
    print(f"Duration: {video_info['duration']:.2f} seconds")
    print(f"FPS: {video_info['fps']}")
    print(f"Width: {video_info['width']}")
    print(f"Height: {video_info['height']}")
    
    frame = extract_single_frame(video_path, output_path)
    print(f"Extracted frame shape: {frame.shape}")
    print(f"Frame saved to: {output_path}")
    print(f"Frame data type: {frame.dtype}")
    
    frames_count = count_frames(video_path)
    print(f"Counted frames in video: {frames_count}")