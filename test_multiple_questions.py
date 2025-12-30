#!/usr/bin/env python3
"""Test multiple questions against the video RAG system."""

import sys
import os
from dotenv import load_dotenv
from rag.query import VideoRAGQuery, OpenAIProvider

# Set UTF-8 encoding for Windows console
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

load_dotenv()

# Question sets organized by category
QUESTION_SETS = {
    "Basic Definition": [
        "What is an API?",
        "What does API stand for?",
        "How would you define an API in simple terms?",
    ],
    "How APIs Work": [
        "How does an API work?",
        "What is the role of an API in communication between systems?",
        "How does data get from one place to another using APIs?",
    ],
    "Restaurant Analogy": [
        "How is an API like a waiter in a restaurant?",
        "In the restaurant analogy, what does the kitchen represent?",
        "What does the menu represent in the API restaurant analogy?",
    ],
    "Real-World Applications": [
        "What are some examples of how APIs are used in everyday life?",
        "How do APIs enable us to book flights online?",
        "How do APIs help us make reservations?",
    ],
    "Conceptual": [
        "Why are APIs important for connectivity?",
        "What role do APIs play in the interactivity we expect from technology?",
        "How do APIs make instant connectivity possible?",
    ]
}

def test_questions(category=None, use_openai=True):
    """Test questions from the specified category or all questions."""
    video_id = "What_is_an_API_in_3_minutes_s7wmiS2mSXY"
    
    print("=" * 70)
    print("Video RAG Question Testing")
    print("=" * 70)
    print(f"\nVideo ID: {video_id}")
    print(f"Using: {'OpenAI GPT-4o-mini' if use_openai else 'MockLLM'}\n")
    
    # Initialize RAG
    rag = VideoRAGQuery()
    
    if use_openai:
        try:
            provider = OpenAIProvider()
            print("✓ OpenAI provider initialized\n")
        except Exception as e:
            print(f"❌ Failed to initialize OpenAI: {e}")
            print("Falling back to MockLLM...\n")
            provider = None
            use_openai = False
    else:
        from rag.query import MockLLM
        provider = MockLLM()
    
    # Select questions to test
    if category and category in QUESTION_SETS:
        questions_to_test = [(category, QUESTION_SETS[category])]
    else:
        questions_to_test = QUESTION_SETS.items()
    
    total_questions = sum(len(q) for _, q in questions_to_test)
    print(f"Testing {total_questions} questions...\n")
    
    results = []
    
    for cat, questions in questions_to_test:
        print(f"\n{'='*70}")
        print(f"Category: {cat}")
        print(f"{'='*70}\n")
        
        for i, question in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] {question}")
            print("-" * 70)
            
            try:
                result = rag.query(video_id, question, provider)
                
                # Show answer (truncated for display)
                answer = result['answer']
                if len(answer) > 300:
                    print(f"Answer: {answer[:300]}...")
                else:
                    print(f"Answer: {answer}")
                
                print(f"\nCitations: {len(result['citations'])} found")
                if result['citations']:
                    first_cite = result['citations'][0]
                    start = int(first_cite['start_sec'])
                    end = int(first_cite['end_sec'])
                    print(f"First citation: {start//60:02d}:{start%60:02d} - {end//60:02d}:{end%60:02d}")
                
                results.append({
                    'category': cat,
                    'question': question,
                    'success': True,
                    'answer_length': len(answer),
                    'citations': len(result['citations'])
                })
                print("✓ Success\n")
                
            except Exception as e:
                print(f"❌ Error: {e}\n")
                results.append({
                    'category': cat,
                    'question': question,
                    'success': False,
                    'error': str(e)
                })
    
    # Summary
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")
    successful = sum(1 for r in results if r['success'])
    print(f"Total questions: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(results) - successful}")
    
    if successful > 0:
        avg_answer_length = sum(r['answer_length'] for r in results if r['success']) / successful
        avg_citations = sum(r['citations'] for r in results if r['success']) / successful
        print(f"Average answer length: {avg_answer_length:.0f} characters")
        print(f"Average citations per answer: {avg_citations:.1f}")
    
    print(f"{'='*70}\n")
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test questions against video RAG")
    parser.add_argument("--category", type=str, help="Test only a specific category", 
                       choices=list(QUESTION_SETS.keys()))
    parser.add_argument("--mock", action="store_true", help="Use MockLLM instead of OpenAI")
    
    args = parser.parse_args()
    
    test_questions(category=args.category, use_openai=not args.mock)

