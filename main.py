"""
SemRAG - Semantic RAG Architecture
AmbedkarGPT - CLI Q&A with Knowledge Graph-Enhanced Retrieval

Implements:
- Semantic Chunking (Algorithm 1)
- Knowledge Graph with Community Detection
- Hybrid Retrieval (Local + Global Graph Search)
- Response Generation with Ollama
"""

import os
import sys
import argparse

from src.chunking.semantic_chunker import SemanticChunker
from src.graph.graph_builder import (
    build_knowledge_graph,
    save_knowledge_graph,
    load_knowledge_graph
)
from src.retrieval.search_engines import SearchEngine, initialize_search_engine
from src.llm.response import ResponseGenerator, initialize_generator
from src.utils.pdf_reader import extract_text_from_pdf


def check_data_exists(data_dir: str) -> bool:
    """Check if knowledge graph and metadata exist."""
    graph_path = os.path.join(data_dir, "knowledge_graph.pkl")
    metadata_path = os.path.join(data_dir, "graph_metadata.pkl")
    return os.path.exists(graph_path) and os.path.exists(metadata_path)


def build_semrag_pipeline(
    source_path: str,
    data_dir: str,
    threshold: float = 0.4,
    ollama_model: str = "mistral"
) -> tuple:
    """
    Build the complete SemRAG pipeline from source document.
    
    Args:
        source_path: Path to source document (PDF or TXT).
        data_dir: Directory for data persistence.
        threshold: Semantic chunking threshold.
        ollama_model: Ollama model name.
        
    Returns:
        Tuple of (search_engine, response_generator).
    """
    os.makedirs(data_dir, exist_ok=True)
    
    # Step 1: Extract text from source
    print(f"\n{'='*60}")
    print("STEP 1: Extracting text from source")
    print(f"{'='*60}")
    
    if source_path.lower().endswith('.pdf'):
        print(f"Reading PDF: {source_path}")
        text = extract_text_from_pdf(source_path)
    else:
        print(f"Reading text file: {source_path}")
        with open(source_path, 'r', encoding='utf-8') as f:
            text = f.read()
    
    print(f"Extracted {len(text)} characters")
    
    # Step 2: Semantic Chunking (Algorithm 1)
    print(f"\n{'='*60}")
    print("STEP 2: Semantic Chunking (Algorithm 1)")
    print(f"{'='*60}")
    
    chunker = SemanticChunker(
        threshold=threshold,
        max_tokens=1024,
        sub_chunk_size=128,
        overlap=32
    )
    
    chunks = chunker.chunk(text)
    print(f"Created {len(chunks)} semantic chunks")
    for i, chunk in enumerate(chunks[:3]):
        preview = chunk[:100].replace('\n', ' ')
        print(f"  Chunk {i+1}: {preview}...")
    if len(chunks) > 3:
        print(f"  ... and {len(chunks) - 3} more chunks")
    
    # Step 3: Build Knowledge Graph & Communities
    print(f"\n{'='*60}")
    print("STEP 3: Building Knowledge Graph & Communities")
    print(f"{'='*60}")
    
    graph, metadata = build_knowledge_graph(
        chunks=chunks,
        spacy_model="en_core_web_sm",
        ollama_model=ollama_model
    )
    
    # Save graph
    graph_path = os.path.join(data_dir, "knowledge_graph.pkl")
    metadata_path = os.path.join(data_dir, "graph_metadata.pkl")
    save_knowledge_graph(graph, metadata, graph_path, metadata_path)
    
    # Step 4: Initialize Search Engine
    print(f"\n{'='*60}")
    print("STEP 4: Initializing Search Engine")
    print(f"{'='*60}")
    
    chroma_path = os.path.join(data_dir, "chroma_db")
    search_engine = SearchEngine(
        graph=graph,
        metadata=metadata,
        chroma_path=chroma_path
    )
    
    # Index chunks and community summaries
    search_engine.index_chunks()
    search_engine.index_community_summaries()
    
    # Initialize module-level engine
    initialize_search_engine(graph, metadata, chroma_path)
    
    # Step 5: Initialize Response Generator
    print(f"\n{'='*60}")
    print("STEP 5: Initializing Response Generator")
    print(f"{'='*60}")
    
    response_gen = ResponseGenerator(
        search_engine=search_engine,
        ollama_model=ollama_model
    )
    
    initialize_generator(search_engine, ollama_model)
    print("Response generator ready!")
    
    print(f"\n{'='*60}")
    print("SemRAG Pipeline Build Complete!")
    print(f"{'='*60}")
    print(f"  - Chunks: {len(chunks)}")
    print(f"  - Entities: {graph.number_of_nodes()}")
    print(f"  - Relationships: {graph.number_of_edges()}")
    print(f"  - Communities: {len(metadata.get('communities', {}))}")
    
    return search_engine, response_gen


def load_semrag_pipeline(
    data_dir: str,
    ollama_model: str = "mistral"
) -> tuple:
    """
    Load existing SemRAG pipeline from disk.
    
    Args:
        data_dir: Directory with persisted data.
        ollama_model: Ollama model name.
        
    Returns:
        Tuple of (search_engine, response_generator).
    """
    print("Loading existing SemRAG pipeline...")
    
    graph_path = os.path.join(data_dir, "knowledge_graph.pkl")
    metadata_path = os.path.join(data_dir, "graph_metadata.pkl")
    chroma_path = os.path.join(data_dir, "chroma_db")
    
    graph, metadata = load_knowledge_graph(graph_path, metadata_path)
    print(f"Loaded graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    
    search_engine = SearchEngine(
        graph=graph,
        metadata=metadata,
        chroma_path=chroma_path
    )
    
    response_gen = ResponseGenerator(
        search_engine=search_engine,
        ollama_model=ollama_model
    )
    
    initialize_search_engine(graph, metadata, chroma_path)
    initialize_generator(search_engine, ollama_model)
    
    print("Pipeline loaded and ready!")
    return search_engine, response_gen


def ask_question(response_gen: ResponseGenerator, question: str, verbose: bool = False):
    """Ask a question and display the answer."""
    print(f"\nQuestion: {question}")
    print("-" * 40)
    
    result = response_gen.generate_answer(question)
    
    print(f"\nAnswer:\n{result['answer']}")
    
    if verbose:
        print(f"\n{'='*40}")
        print("Sources:")
        print(f"  - Local chunks used: {result['sources']['local_chunks']}")
        print(f"  - Community summaries used: {result['sources']['community_summaries']}")
        
        if result['local_results']:
            print("\nTop local results:")
            for i, r in enumerate(result['local_results'][:2], 1):
                preview = r['text'][:150].replace('\n', ' ')
                print(f"  {i}. [Score: {r['score']:.3f}] {preview}...")
        
        if result['global_results']:
            print("\nGlobal context:")
            for i, r in enumerate(result['global_results'][:2], 1):
                print(f"  {i}. {r['summary'][:200]}...")
    
    print()


def run_cli():
    """Run the SemRAG CLI application."""
    parser = argparse.ArgumentParser(
        description="AmbedkarGPT - SemRAG Architecture CLI"
    )
    parser.add_argument(
        "--source",
        default="Ambedkar_book.pdf",
        help="Path to source document (PDF or TXT)"
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory for data persistence"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the pipeline from source"
    )
    parser.add_argument(
        "--model",
        default="mistral",
        help="Ollama model to use (default: mistral)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Semantic chunking threshold (default: 0.4)"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Ask a single question and exit"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed sources and scores"
    )
    
    args = parser.parse_args()
    
    # Check source exists for rebuild
    if args.rebuild or not check_data_exists(args.data_dir):
        if not os.path.exists(args.source):
            print(f"ERROR: Source file not found: {args.source}")
            sys.exit(1)
        
        search_engine, response_gen = build_semrag_pipeline(
            source_path=args.source,
            data_dir=args.data_dir,
            threshold=args.threshold,
            ollama_model=args.model
        )
    else:
        search_engine, response_gen = load_semrag_pipeline(
            data_dir=args.data_dir,
            ollama_model=args.model
        )
    
    # Single question mode
    if args.question:
        ask_question(response_gen, args.question, args.verbose)
        return
    
    # Interactive mode
    print("\n" + "="*60)
    print("SemRAG Interactive Q&A - AmbedkarGPT")
    print("="*60)
    print("Commands:")
    print("  Type your question and press Enter")
    print("  'exit' or 'quit' to exit")
    print("  'verbose on/off' to toggle detailed output")
    print("="*60)
    
    verbose = args.verbose
    
    while True:
        try:
            q = input("\nYour question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        
        if not q:
            continue
        
        if q.lower() in {'exit', 'quit'}:
            print("Goodbye!")
            break
        
        if q.lower() == 'verbose on':
            verbose = True
            print("Verbose mode enabled")
            continue
        elif q.lower() == 'verbose off':
            verbose = False
            print("Verbose mode disabled")
            continue
        
        ask_question(response_gen, q, verbose)


if __name__ == "__main__":
    run_cli()