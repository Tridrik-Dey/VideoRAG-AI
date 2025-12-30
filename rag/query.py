import os
import json
import numpy as np
import faiss
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from rag.utils import get_index_dir
from dotenv import load_dotenv

load_dotenv()

class LLMProvider:
    def generate_answer(self, query: str, context_chunks: list) -> str:
        raise NotImplementedError

class MockLLM(LLMProvider):
    def generate_answer(self, query: str, context_chunks: list) -> str:
        # Simple extractive mock: just combine the first few sentences of most relevant chunk
        if not context_chunks:
            return "I couldn't find any relevant information in the video."
        
        best_chunk = context_chunks[0]["text"]
        return f"Based on the video, {best_chunk[:200]}..."

class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str = None, model: str = None):
        # Use API key from parameter, environment variable, or raise error
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable or pass api_key parameter.")
        
        self.client = OpenAI(api_key=api_key)
        # Use model from parameter, environment variable, or default
        self.model = model or os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

    def generate_answer(self, query: str, context_chunks: list) -> str:
        if not context_chunks:
            return "I couldn't find any relevant information in the video to answer your question."
        
        # Format context with timestamps for better reference
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            start_min = int(chunk.get('start_sec', 0) // 60)
            start_sec = int(chunk.get('start_sec', 0) % 60)
            end_min = int(chunk.get('end_sec', 0) // 60)
            end_sec = int(chunk.get('end_sec', 0) % 60)
            timestamp = f"{start_min:02d}:{start_sec:02d}-{end_min:02d}:{end_sec:02d}"
            context_parts.append(f"[{timestamp}] {chunk['text']}")
        
        context_text = "\n\n".join(context_parts)
        
        prompt = f"""You are answering questions based on a video transcript. Use ONLY the information provided in the transcript snippets below. 

If the answer cannot be found in the provided transcript snippets, clearly state that the information is not available in the video.

Video Transcript Snippets:
{context_text}

Question: {query}

Provide a clear, concise answer based on the video transcript. If relevant, you can reference the timestamps where the information appears."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3  # Slightly higher for more natural responses
        )
        return response.choices[0].message.content

class VideoRAGQuery:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model = SentenceTransformer(model_name)
    
    def retrieve(self, video_id: str, query: str, top_k: int = 6):
        index_dir = get_index_dir(video_id)
        index_path = os.path.join(index_dir, "index.faiss")
        chunks_path = os.path.join(index_dir, "chunks.jsonl")
        
        if not os.path.exists(index_path) or not os.path.exists(chunks_path):
            return []
        
        # Load index
        index = faiss.read_index(index_path)
        
        # Load chunks
        chunks = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                chunks.append(json.loads(line))
        
        # Embed query
        query_vector = self.model.encode([query], normalize_embeddings=True)
        
        # Search
        distances, indices = index.search(np.array(query_vector).astype("float32"), top_k)
        
        results = []
        for i in indices[0]:
            if i != -1 and i < len(chunks):
                results.append(chunks[i])
        
        return results

    def query(self, video_id: str, query: str, provider: LLMProvider):
        chunks = self.retrieve(video_id, query)
        answer = provider.generate_answer(query, chunks)
        
        citations = []
        for c in chunks:
            citations.append({
                "start_sec": c["start_sec"],
                "end_sec": c["end_sec"],
                "text": c["text"]
            })
            
        return {
            "answer": answer,
            "citations": citations
        }
