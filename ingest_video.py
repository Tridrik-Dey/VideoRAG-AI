#!/usr/bin/env python3
"""Script to ingest a video file programmatically."""

import os
import sys
import json
import re
import shutil
import glob

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from rag.utils import get_video_dir
from rag.ingest import extract_audio, transcribe_audio, check_ffmpeg
from rag.index import VideoIndexer

def sanitize_video_id(filename: str) -> str:
    """Sanitize filename to create a valid video_id."""
    # Remove extension
    video_id = os.path.splitext(filename)[0]
    # Replace spaces first
    video_id = video_id.replace(" ", "_")
    # Replace ASCII problematic chars
    video_id = re.sub(r'[<>:"/\\|?*]', '_', video_id)
    # Replace Unicode full-width question mark (U+FF1F) and other problematic Unicode chars
    video_id = video_id.replace('\uff1f', '_')  # Full-width question mark
    video_id = video_id.replace('？', '_')  # Also try direct replacement
    # Replace any other non-ASCII characters that might cause issues
    # Keep only ASCII alphanumeric, underscore, dash, and dot
    video_id = re.sub(r'[^\w\-.]', '_', video_id)
    # Remove any consecutive underscores
    video_id = re.sub(r'_+', '_', video_id).strip('_')
    return video_id

def ingest_video(video_path: str):
    """Ingest a video file: extract audio, transcribe, and index."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    if not check_ffmpeg():
        raise RuntimeError("ffmpeg not found. Please install ffmpeg.")
    
    # Get video filename and create video_id
    filename = os.path.basename(video_path)
    video_id = sanitize_video_id(filename)
    
    print(f"Video ID: {video_id}")
    print(f"Processing video: {video_path}")
    
    # Get video directory
    video_dir = get_video_dir(video_id)
    target_video_path = os.path.join(video_dir, "input.mp4")
    
    # 1. Copy video to data directory
    print("Step 1/4: Copying video...")
    shutil.copy2(video_path, target_video_path)
    print(f"  ✓ Video copied to {target_video_path}")
    
    # 2. Extract audio
    print("Step 2/4: Extracting audio...")
    audio_path = os.path.join(video_dir, "audio.wav")
    extract_audio(target_video_path, audio_path)
    print(f"  ✓ Audio extracted to {audio_path}")
    
    # 3. Transcribe
    print("Step 3/4: Transcribing audio (this may take a while)...")
    transcript_path = transcribe_audio(audio_path, video_id)
    print(f"  ✓ Transcript saved to {transcript_path}")
    
    # 4. Index
    print("Step 4/4: Indexing...")
    with open(transcript_path, "r", encoding="utf-8") as f:
        transcript = json.load(f)
    
    indexer = VideoIndexer()
    index_dir = indexer.create_index(video_id, transcript)
    print(f"  ✓ Index created in {index_dir}")
    
    print(f"\n✅ Video '{video_id}' processed successfully!")
    print(f"You can now query this video in the Streamlit app.")

def find_video_in_directory(directory: str):
    """Find video files in a directory, handling Unicode filenames."""
    video_extensions = ['*.mp4', '*.mov', '*.mkv', '*.avi']
    videos = []
    for ext in video_extensions:
        pattern = os.path.join(directory, ext)
        videos.extend(glob.glob(pattern))
    return videos

if __name__ == "__main__":
    video_path = None
    
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        # Auto-find video in C:\Users\Admin
        admin_dir = r"C:\Users\Admin"
        if os.path.exists(admin_dir):
            videos = find_video_in_directory(admin_dir)
            if videos:
                video_path = videos[0]
                try:
                    print(f"Found video: {os.path.basename(video_path)}")
                except UnicodeEncodeError:
                    print("Found video file (filename contains special characters)")
            else:
                print("No video files found in C:\\Users\\Admin")
                sys.exit(1)
        else:
            print("Directory C:\\Users\\Admin not found")
            sys.exit(1)
    
    if not video_path:
        print("No video file specified")
        sys.exit(1)
    
    try:
        ingest_video(video_path)
    except Exception as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

