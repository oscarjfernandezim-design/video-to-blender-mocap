import cv2
import os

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

if __name__ == "__main__":
    video_path = "data\\walk_cycle.mp4"  # Replace with your video path
    video_info = get_video_info(video_path)
    print(f"Frames in video: {video_info['total_frames']}")
    print(f"Duration: {video_info['duration']:.2f} seconds")
    print(f"FPS: {video_info['fps']}")
    print(f"Width: {video_info['width']}")
    print(f"Height: {video_info['height']}")