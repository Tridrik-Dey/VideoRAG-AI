import os

def format_hhmmss(seconds: float) -> str:
    """Formats seconds into HH:MM:SS string."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def get_video_dir(video_id: str) -> str:
    """Returns the base directory for a specific video."""
    path = os.path.join("data", "videos", video_id)
    os.makedirs(path, exist_ok=True)
    return path

def get_index_dir(video_id: str) -> str:
    """Returns the index directory for a specific video."""
    path = os.path.join(get_video_dir(video_id), "index")
    os.makedirs(path, exist_ok=True)
    return path
