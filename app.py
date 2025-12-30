import streamlit as st
import os
import shutil
import json
import re
from dotenv import load_dotenv

from rag.utils import get_video_dir, format_hhmmss
from rag.ingest import extract_audio, transcribe_audio, check_ffmpeg
from rag.index import VideoIndexer
from rag.query import VideoRAGQuery, MockLLM, OpenAIProvider

load_dotenv()

st.set_page_config(page_title="Video Knowledge RAG Agent", layout="wide")

def main():
    st.sidebar.title("Video RAG Agent")
    page = st.sidebar.radio("Go to", ["Ingest", "Chat"])

    if page == "Ingest":
        render_ingest()
    else:
        render_chat()

def render_ingest():
    st.header("🎞️ Ingest Video")
    
    if not check_ffmpeg():
        st.error("❌ `ffmpeg` not found. Please install ffmpeg and add it to your PATH.")
        return

    uploaded_file = st.file_uploader("Upload a video", type=["mp4", "mov", "mkv"])
    
    if uploaded_file:
        # Sanitize video_id to avoid path issues with special characters
        video_id = uploaded_file.name.split('.')[0]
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
        video_dir = get_video_dir(video_id)
        video_path = os.path.join(video_dir, "input.mp4")
        
        if st.button("Process & Index"):
            try:
                with st.status("Processing video...", expanded=True) as status:
                    # 1. Save Video
                    st.write("Saving video...")
                    with open(video_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # 2. Extract Audio
                    st.write("Extracting audio...")
                    audio_path = os.path.join(video_dir, "audio.wav")
                    try:
                        extract_audio(video_path, audio_path)
                    except Exception as e:
                        st.error(f"❌ Error extracting audio: {str(e)}")
                        raise
                    
                    # 3. Transcribe
                    st.write("Transcribing (this may take a while)...")
                    try:
                        transcript_path = transcribe_audio(audio_path, video_id)
                    except Exception as e:
                        st.error(f"❌ Error transcribing audio: {str(e)}")
                        raise
                    
                    # 4. Index
                    st.write("Indexing...")
                    try:
                        with open(transcript_path, "r", encoding="utf-8") as f:
                            transcript = json.load(f)
                        
                        indexer = VideoIndexer()
                        indexer.create_index(video_id, transcript)
                    except Exception as e:
                        st.error(f"❌ Error indexing: {str(e)}")
                        raise
                    
                    status.update(label="✅ Ingestion Complete!", state="complete", expanded=False)
                st.success(f"Video '{video_id}' processed successfully!")
            except Exception as e:
                st.error(f"❌ Processing failed: {str(e)}")
                import traceback
                with st.expander("Show error details"):
                    st.code(traceback.format_exc())

def render_chat():
    st.header("💬 Chat with Video")
    
    # Initialize session state for video seeking
    if "video_start_time" not in st.session_state:
        st.session_state.video_start_time = 0

    # Get list of processed videos
    video_dirs = []
    if os.path.exists("data/videos"):
        video_dirs = [d for d in os.listdir("data/videos") if os.path.isdir(os.path.join("data/videos", d))]
    
    if not video_dirs:
        st.warning("No videos ingested yet. Please go to the 'Ingest' page.")
        return

    selected_video = st.selectbox("Select a video", video_dirs)
    video_path = os.path.join("data", "videos", selected_video, "input.mp4")

    # Layout for Video and Chat
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Video Player")
        if os.path.exists(video_path):
            st.video(video_path, start_time=st.session_state.video_start_time)
        else:
            st.error("Video file not found.")

    with col2:
        st.subheader("Chat")
        # LLM Settings
        st.sidebar.subheader("LLM Settings")
        
        # Check if OpenAI API key is available
        openai_api_key = os.getenv("OPENAI_API_KEY")
        openai_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        
        if openai_api_key:
            # Use OpenAI by default
            use_openai = st.sidebar.checkbox("Use OpenAI", value=True)
            
            if use_openai:
                # Allow override of API key in sidebar if needed
                api_key_override = st.sidebar.text_input(
                    "OpenAI API Key (optional override)", 
                    value="", 
                    type="password",
                    help="Leave empty to use environment variable"
                )
                api_key = api_key_override if api_key_override else openai_api_key
                provider = OpenAIProvider(api_key=api_key, model=openai_model)
                st.sidebar.success(f"Using {openai_model}")
            else:
                st.sidebar.info("Using MockLLM (extractive answers).")
                provider = MockLLM()
        else:
            st.sidebar.warning("OpenAI API key not found. Using MockLLM.")
            st.sidebar.info("Set OPENAI_API_KEY in .env file to use GPT models.")
            provider = MockLLM()

        query_text = st.text_input("Ask a question about the video:")
        
        if query_text:
            rag = VideoRAGQuery()
            with st.spinner("Searching and generating answer..."):
                result = rag.query(selected_video, query_text, provider)
                
                st.markdown(f"#### Answer\n{result['answer']}")
                
                st.markdown("#### Citations")
                for i, cit in enumerate(result['citations']):
                    time_range = f"[{format_hhmmss(cit['start_sec'])} – {format_hhmmss(cit['end_sec'])}]"
                    with st.expander(f"📍 {time_range}"):
                        st.write(cit['text'])
                        if st.button(f"▶️ Play from {format_hhmmss(cit['start_sec'])}", key=f"play_{i}"):
                            st.session_state.video_start_time = int(cit['start_sec'])
                            st.rerun()


if __name__ == "__main__":
    main()
