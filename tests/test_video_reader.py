import os
import cv2
import numpy as np
import pytest

from src.video_to_blender_mocap.video_reader import get_video_info, extract_single_frame, count_frames

@pytest.fixture
def sample_video_path(tmp_path):
    # Create a temporary video file for testing
    video_path = tmp_path / "test_video.avi"
    width, height, fps, total_frames = 64, 48, 25.0, 10
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to open video writer"
    
    for i in range(total_frames):
        frame = np.full((height, width, 3), fill_value=i * 25, dtype=np.uint8)  # Create a simple gradient frame
        writer.write(frame)
        
    writer.release()
    return str(video_path)
    


# Test the get_video_info function
def test_get_video_info(sample_video_path):
    info = get_video_info(sample_video_path)
    assert info["total_frames"] == 10
    assert info["fps"] == pytest.approx(25.0)
    assert info["width"] == 64
    assert info["height"] == 48
    assert info["duration"] == pytest.approx(0.4)

# Test the count_frames function
def test_count_frames(sample_video_path):
    info = get_video_info(sample_video_path)
    frame_count = count_frames(sample_video_path)
    
    assert frame_count == 10
    assert frame_count == info["total_frames"]
    

# Test the extract_single_frame function
def test_extract_single_frame(sample_video_path, tmp_path):
    nested_output = tmp_path / "nested" / "output_frame.jpg"
    frame = extract_single_frame(sample_video_path, str(nested_output))
    
    assert os.path.exists(nested_output)
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (48, 64, 3)  # Check if the frame has the correct dimensions
    assert frame.dtype == np.uint8  # Check if the frame has the correct data type

def test_nonexistent_video_path(tmp_path):
    
    ghost_path = str(tmp_path / "nonexistent_video.mp4")
    
    with pytest.raises(FileNotFoundError):
        get_video_info("nonexistent_video.mp4")
    with pytest.raises(FileNotFoundError):
        extract_single_frame("nonexistent_video.mp4", "output.jpg")
    with pytest.raises(FileNotFoundError):
        count_frames("nonexistent_video.mp4")
        
def test_invalid_video_file(tmp_path):
    fake_video_path = tmp_path / "fake_video.txt"
    fake_video_path.write_text("This is not a video file.",encoding="utf-8")
    
    with pytest.raises(ValueError):
        get_video_info(str(fake_video_path))
        
    with pytest.raises(ValueError):
        extract_single_frame(str(fake_video_path), "output.jpg")
        
    with pytest.raises(ValueError):
        count_frames(str(fake_video_path))

def test_unwritable_output_path_raises_io_error(sample_video_path, tmp_path):
    # Create a directory instead of a file to simulate an unwritable output path
    unwritable_output_path = tmp_path / "unwritable_dir.jpg"
    unwritable_output_path.mkdir()
    
    with pytest.raises(IOError):
        extract_single_frame(sample_video_path, str(unwritable_output_path))