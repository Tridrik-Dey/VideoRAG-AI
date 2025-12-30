import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from rag.utils import get_index_dir

class VideoIndexer:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
    
    def chunk_transcript(self, transcript: list, video_id: str, min_chunk_duration: float = 20.0, max_chunk_duration: float = 40.0):
        """Chunks transcript segments into windows of ~20-40 seconds."""
        chunks = []
        current_chunk_text = []
        current_start = 0.0
        current_duration = 0.0
        chunk_id = 0
        
        for i, segment in enumerate(transcript):
            if not current_chunk_text:
                current_start = segment["start"]
            
            current_chunk_text.append(segment["text"])
            current_duration = segment["end"] - current_start
            
            # If we reached the minimum window or it's the last segment
            if current_duration >= min_chunk_duration or i == len(transcript) - 1:
                chunks.append({
                    "video_id": video_id,
                    "chunk_id": chunk_id,
                    "start_sec": current_start,
                    "end_sec": segment["end"],
                    "text": " ".join(current_chunk_text)
                })
                chunk_id += 1
                current_chunk_text = []
                current_duration = 0.0
        
        return chunks

    def create_index(self, video_id: str, transcript: list):
        """Creates and persists FAISS index and chunks."""
        chunks = self.chunk_transcript(transcript, video_id)
        texts = [c["text"] for c in chunks]
        
        # Generate embeddings
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        
        # Create FAISS index (Cosine Similarity via Inner Product on normalized vectors)
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(np.array(embeddings).astype("float32"))
        
        # Save
        index_dir = get_index_dir(video_id)
        # Ensure directory exists (double-check)
        os.makedirs(index_dir, exist_ok=True)
        
        # Verify directory was created
        if not os.path.exists(index_dir):
            raise RuntimeError(f"Failed to create index directory: {index_dir}")
        
        index_path = os.path.join(index_dir, "index.faiss")
        faiss.write_index(index, index_path)
        
        chunks_path = os.path.join(index_dir, "chunks.jsonl")
        with open(chunks_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk) + "\n")
        
        return index_dir
