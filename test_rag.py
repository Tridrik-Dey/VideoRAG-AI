#!/usr/bin/env python3
"""Test script to verify RAG functionality."""

import sys
from rag.query import VideoRAGQuery, MockLLM

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def test_rag():
    """Test the RAG query functionality."""
    video_id = "What_is_an_API_in_3_minutes_s7wmiS2mSXY"
    
    print("=" * 60)
    print("Testing Video RAG System")
    print("=" * 60)
    print(f"\nVideo ID: {video_id}\n")
    
    # Initialize RAG query system
    rag = VideoRAGQuery()
    provider = MockLLM()
    
    # Test queries
    test_queries = [
        "What is an API?",
        "What does API stand for?",
        "How does an API work?",
        "Give me an example of an API"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*60}")
        print(f"Test Query {i}: {query}")
        print(f"{'='*60}")
        
        try:
            result = rag.query(video_id, query, provider)
            
            print(f"\nAnswer:")
            print(f"  {result['answer']}")
            
            print(f"\nCitations ({len(result['citations'])} found):")
            for j, citation in enumerate(result['citations'][:3], 1):  # Show first 3
                start = int(citation['start_sec'])
                end = int(citation['end_sec'])
                minutes_start = start // 60
                seconds_start = start % 60
                minutes_end = end // 60
                seconds_end = end % 60
                print(f"  [{j}] {minutes_start:02d}:{seconds_start:02d} - {minutes_end:02d}:{seconds_end:02d}")
                print(f"      {citation['text'][:150]}...")
            
            print("  ✓ Query successful!")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print("Testing Complete!")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    test_rag()

