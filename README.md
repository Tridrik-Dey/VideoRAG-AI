# 🎥 VideoRAG-AI: Video Knowledge RAG Agent

VideoRAG-AI is a powerful Retrieval-Augmented Generation (RAG) agent that allows you to "talk" to your videos. It transcribes video content, indexes it using vector embeddings, and enables natural language querying with precise timestamped citations and a synchronized video player.

## 🚀 Features

- **🎞️ Video Ingestion**: Easily upload and process MP4, MOV, or MKV files.
- **🎙️ Automatic Transcription**: Uses `faster-whisper` for high-accuracy, efficient local transcription.
- **🔍 Semantic Search**: Indexes transcripts using `BAAI/bge-small-en-v1.5` embeddings and `FAISS` for fast, relevant retrieval.
- **💬 Smart Chat**: Query video content using OpenAI's GPT models (or an extractive MockLLM).
- **📍 Precise Citations**: Get answers with exact timestamps and "Play from" links that jump directly to the relevant part of the video.
- **💻 Interactive UI**: Built with Streamlit for a seamless, modern user experience.

## 🛠️ Tech Stack

- **Frontend/App Framework**: [Streamlit](https://streamlit.io/)
- **Transcription**: [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)
- **Embeddings**: [Sentence-Transformers](https://www.sbert.net/) (`BAAI/bge-small-en-v1.5`)
- **Vector Database**: [FAISS](https://github.com/facebookresearch/faiss)
- **LLM**: [OpenAI GPT-4o-mini](https://openai.com/)
- **Audio Processing**: [FFmpeg](https://ffmpeg.org/)

## 📋 Prerequisites

Before you begin, ensure you have the following installed:
- Python 3.9+
- **FFmpeg**: Required for audio extraction.
  - **Windows**: `choco install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org/download.html).
  - **macOS**: `brew install ffmpeg`
  - **Linux**: `sudo apt install ffmpeg`

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Tridrik-Dey/VideoRAG-AI.git
   cd VideoRAG-AI
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure Environment Variables**:
   Create a `.env` file in the root directory:
   ```env
   OPENAI_API_KEY=your_api_key_here
   OPENAI_CHAT_MODEL=gpt-4o-mini
   ```

## 🎯 Usage

1. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```

2. **Ingest a Video**:
   - Navigate to the **Ingest** tab in the sidebar.
   - Upload your video file.
   - Click **Process & Index**.

3. **Chat with Video**:
   - Navigate to the **Chat** tab.
   - Select your processed video.
   - Ask questions and explore the answers with citations!

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
