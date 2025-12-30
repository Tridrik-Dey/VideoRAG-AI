import os
import subprocess
import json
from faster_whisper import WhisperModel
from rag.utils import get_video_dir

def check_ffmpeg():
    """Checks if ffmpeg is installed."""
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        try:
            # Check if static_ffmpeg is available and can provide the binary
            import static_ffmpeg
            return True
        except ImportError:
            return False

def extract_audio(video_path: str, audio_path: str):
    """Extracts audio from video using ffmpeg."""
    if not check_ffmpeg():
        raise RuntimeError("ffmpeg not found. Please install ffmpeg.")
    
    # Use static_ffmpeg if available
    ffmpeg_cmd = "ffmpeg"
    try:
        import static_ffmpeg
        # static_ffmpeg adds the binary to the path when imported or initialized
        # but sometimes it's better to get the path explicitly if possible
        # for our case, just calling "ffmpeg" often works if add_paths was called
        static_ffmpeg.add_paths()
    except ImportError:
        pass

    cmd = [
        ffmpeg_cmd, "-i", video_path,
        "-vn", "-acodec", "pcm_s16le",
        "-ar", "16000", "-ac", "1",
        "-y", audio_path
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr if e.stderr else "Unknown ffmpeg error"
        raise RuntimeError(f"ffmpeg failed: {error_msg}")

def transcribe_audio(audio_path: str, video_id: str, model_size: str = "small"):
    """Transcribes audio using faster-whisper and saves as JSON."""
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(audio_path, beam_size=5)
    
    transcript = []
    for segment in segments:
        transcript.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text.strip()
        })
    
    video_dir = get_video_dir(video_id)
    transcript_path = os.path.join(video_dir, "transcript.json")
    
    with open(transcript_path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, indent=2)
    
    return transcript_path
