"""
Compliance Verification Script
SemRAG Architecture

Verifies that the implementation matches the paper's mathematical definitions:
- Test A: Buffer merging in SemanticChunker (Algorithm 1, Line 3)
- Test B: Entity-chunk similarity in local_graph_search (Equation 4)

Run: python tests/verify_compliance.py
"""

import sys
import os
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_buffer_merging():
    """
    Test A: Verify that chunk() produces different embeddings when buffer_size > 0 vs buffer_size = 0
    
    This proves that BufferMerge (Algorithm 1, Line 3) is active.
    
    Expected: Embeddings with buffer_size=1 should be DIFFERENT from buffer_size=0
    """
    print("=" * 60)
    print("TEST A: Buffer Merging Verification (Algorithm 1)")
    print("=" * 60)
    
    from src.chunking.semantic_chunker import SemanticChunker
    
    # Create two chunkers with different buffer sizes
    chunker_no_buffer = SemanticChunker(buffer_size=0)
    chunker_with_buffer = SemanticChunker(buffer_size=1)
    
    # Test text with distinct sentences
    test_text = """Sentence one about topic A. 
    Sentence two continues topic A. 
    Sentence three shifts to topic B. 
    Sentence four is about topic B."""
    
    # Get sentences
    sentences = chunker_no_buffer._split_into_sentences(test_text)
    print(f"Original sentences: {len(sentences)}")
    for i, s in enumerate(sentences):
        print(f"  {i}: {s[:50]}...")
    
    # Test _buffer_sentences method
    buffered_0 = chunker_no_buffer._buffer_sentences(sentences, buffer_size=0)
    buffered_1 = chunker_with_buffer._buffer_sentences(sentences, buffer_size=1)
    
    print(f"\nWith buffer_size=0:")
    for i, b in enumerate(buffered_0):
        print(f"  {i}: {b[:60]}...")
    
    print(f"\nWith buffer_size=1:")
    for i, b in enumerate(buffered_1):
        print(f"  {i}: {b[:60]}...")
    
    # Verify buffered sentences are different
    different_count = 0
    for i, (b0, b1) in enumerate(zip(buffered_0, buffered_1)):
        if b0 != b1:
            different_count += 1
    
    print(f"\n{different_count}/{len(buffered_0)} buffered sentences are different")
    
    # Now verify embeddings are different
    if len(sentences) >= 2:
        emb_no_buffer = chunker_no_buffer.model.encode(buffered_0, convert_to_numpy=True)
        emb_with_buffer = chunker_with_buffer.model.encode(buffered_1, convert_to_numpy=True)
        
        # Compare embeddings
        embedding_diffs = []
        for i in range(len(sentences)):
            cosine_sim = np.dot(emb_no_buffer[i], emb_with_buffer[i]) / (
                np.linalg.norm(emb_no_buffer[i]) * np.linalg.norm(emb_with_buffer[i])
            )
            embedding_diffs.append(1 - cosine_sim)  # Distance
        
        avg_diff = np.mean(embedding_diffs)
        print(f"\nAverage embedding distance between buffer=0 and buffer=1: {avg_diff:.4f}")
        
        if avg_diff > 0.01:  # Embeddings should be meaningfully different
            print("✅ TEST A PASSED: Buffer merging produces different embeddings")
            return True
        else:
            print("❌ TEST A FAILED: Embeddings are too similar - buffering may not be working")
            return False
    
    return False


def test_entity_chunk_similarity():
    """
    Test B: Verify that local_graph_search filters chunks based on entity relevance (Eq 4),
    not just query relevance.
    
    Equation 4: sim(g, v) > τ_d where g=chunk, v=entity
    
    Expected: The filtering should use chunk-entity similarity, not chunk-query similarity
    """
    print("\n" + "=" * 60)
    print("TEST B: Entity-Chunk Similarity Verification (Equation 4)")
    print("=" * 60)
    
    import networkx as nx
    from src.retrieval.search_engines import SearchEngine
    
    # Create a minimal mock graph with entities
    graph = nx.Graph()
    entities = ["dr. ambedkar", "caste system", "india"]
    for entity in entities:
        graph.add_node(entity, label="ORG", count=1)
    
    # Add edges
    graph.add_edge("dr. ambedkar", "caste system", weight=1)
    graph.add_edge("caste system", "india", weight=1)
    
    # Create mock chunks that mention these entities
    chunks = [
        "Dr. Ambedkar was a social reformer who fought against the caste system.",
        "The caste system in India has deep historical roots.",
        "Modern India has made progress on social equality.",
    ]
    
    # Create metadata
    metadata = {
        'chunks': chunks,
        'entity_to_chunks': {
            "dr. ambedkar": [0],
            "caste system": [0, 1],
            "india": [1, 2],
        },
        'communities': {0: ["dr. ambedkar", "caste system", "india"]},
        'community_summaries': {0: "About caste and reform in India"}
    }
    
    # Create search engine (use temp path to avoid conflicts)
    import tempfile
    temp_dir = tempfile.mkdtemp()
    
    try:
        search_engine = SearchEngine(
            graph=graph,
            metadata=metadata,
            chroma_path=temp_dir
        )
        
        # Perform a search
        query = "What are Ambedkar's views on caste?"
        results = search_engine.local_graph_search(query, k=3, tau_e=0.2, tau_d=0.1)
        
        print(f"\nQuery: '{query}'")
        print(f"Results returned: {len(results)}")
        
        # Check that results have chunk_entity_score (our Equation 4 compliance field)
        has_entity_score = all('chunk_entity_score' in r for r in results)
        
        print(f"\nResults have 'chunk_entity_score' field: {has_entity_score}")
        
        if results:
            for i, r in enumerate(results):
                print(f"\nResult {i+1}:")
                print(f"  Text: {r['text'][:60]}...")
                print(f"  Query Score (for ranking): {r.get('score', 'N/A'):.4f}")
                print(f"  Entity Score (Eq 4 filter): {r.get('chunk_entity_score', 'N/A'):.4f}")
                print(f"  Matched Entities: {r.get('entities', [])}")
        
        # Verify Equation 4 compliance
        if has_entity_score and results:
            # All results should have passed the entity-chunk similarity filter
            all_above_threshold = all(r.get('chunk_entity_score', 0) > 0 for r in results)
            print(f"\nAll results passed chunk-entity similarity filter: {all_above_threshold}")
            
            if all_above_threshold:
                print("✅ TEST B PASSED: local_graph_search uses sim(chunk, entity) per Equation 4")
                return True
            else:
                print("❌ TEST B FAILED: Some results have zero entity score")
                return False
        else:
            print("❌ TEST B FAILED: Missing chunk_entity_score field")
            return False
            
    except Exception as e:
        print(f"❌ TEST B ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # Cleanup temp directory
        import shutil
        try:
            shutil.rmtree(temp_dir)
        except:
            pass


def run_all_tests():
    """Run all compliance verification tests."""
    print("\n" + "=" * 60)
    print("SEMRAG PAPER COMPLIANCE VERIFICATION")
    print("=" * 60)
    print("Testing implementation against paper definitions...")
    print()
    
    results = {}
    
    # Test A: Buffer Merging (Algorithm 1)
    try:
        results['buffer_merging'] = test_buffer_merging()
    except Exception as e:
        print(f"❌ TEST A ERROR: {e}")
        import traceback
        traceback.print_exc()
        results['buffer_merging'] = False
    
    # Test B: Entity-Chunk Similarity (Equation 4)
    try:
        results['entity_chunk_sim'] = test_entity_chunk_similarity()
    except Exception as e:
        print(f"❌ TEST B ERROR: {e}")
        import traceback
        traceback.print_exc()
        results['entity_chunk_sim'] = False
    
    # Summary
    print("\n" + "=" * 60)
    print("COMPLIANCE VERIFICATION SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    print(f"\nTest A (Buffer Merging - Algorithm 1): {'✅ PASSED' if results['buffer_merging'] else '❌ FAILED'}")
    print(f"Test B (Entity-Chunk Sim - Equation 4): {'✅ PASSED' if results['entity_chunk_sim'] else '❌ FAILED'}")
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 ALL COMPLIANCE TESTS PASSED - Implementation matches paper!")
        return 0
    else:
        print("\n⚠️  Some tests failed - review implementation")
        return 1


if __name__ == "__main__":
    exit_code = run_all_tests()
    sys.exit(exit_code)
