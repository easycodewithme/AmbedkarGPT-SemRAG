"""
Knowledge Graph Builder
SemRAG Architecture

Builds a knowledge graph from text chunks using:
- Entity extraction with spaCy
- Graph construction with NetworkX
- Community detection with python-louvain
- Summary generation with Ollama
"""

import pickle
import os
from typing import List, Dict, Tuple, Set, Optional
import networkx as nx
import spacy
from collections import defaultdict
import requests
import json
from tqdm import tqdm


class KnowledgeGraphBuilder:
    """
    Builds and manages a knowledge graph from text chunks.
    
    Pipeline:
    1. Extract entities from each chunk using spaCy
    2. Build graph where nodes=entities, edges=co-occurrence
    3. Detect communities using Louvain algorithm
    4. Generate summaries for each community using Ollama
    """
    
    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        ollama_model: str = "mistral",
        ollama_url: str = "http://localhost:11434"
    ):
        """
        Initialize the knowledge graph builder.
        
        Args:
            spacy_model: spaCy model for entity extraction.
            ollama_model: Ollama model for summary generation.
            ollama_url: URL for Ollama API.
        """
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            print(f"Downloading spaCy model: {spacy_model}")
            os.system(f"python -m spacy download {spacy_model}")
            self.nlp = spacy.load(spacy_model)
        
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url
        self.graph = nx.Graph()
        self.entity_to_chunks: Dict[str, List[int]] = defaultdict(list)
        self.chunk_to_entities: Dict[int, List[str]] = defaultdict(list)
        self.chunks: List[str] = []
        self.communities: Dict[int, Set[str]] = {}
        self.community_summaries: Dict[int, str] = {}
    
    def extract_entities(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract named entities from text using spaCy.
        
        Returns:
            List of (entity_text, entity_label) tuples.
        """
        doc = self.nlp(text)
        entities = []
        
        for ent in doc.ents:
            # Normalize entity text
            entity_text = ent.text.strip().lower()
            if len(entity_text) > 1:  # Filter single chars
                entities.append((entity_text, ent.label_))
        
        return entities
    
    def build_graph(self, chunks: List[str]) -> nx.Graph:
        """
        Build a knowledge graph from text chunks.
        
        Nodes = Unique entities
        Edges = Co-occurrence in same chunk (weighted by frequency)
        
        Args:
            chunks: List of text chunks.
            
        Returns:
            NetworkX graph.
        """
        self.chunks = chunks
        self.graph = nx.Graph()
        self.entity_to_chunks = defaultdict(list)
        self.chunk_to_entities = defaultdict(list)
        
        # Extract entities from each chunk with progress bar
        for chunk_idx, chunk in enumerate(tqdm(chunks, desc="Extracting entities")):
            entities = self.extract_entities(chunk)
            unique_entities = list(set([e[0] for e in entities]))
            
            # Track entity-chunk relationships
            for entity in unique_entities:
                self.entity_to_chunks[entity].append(chunk_idx)
                self.chunk_to_entities[chunk_idx].append(entity)
            
            # Add nodes with entity type info
            for entity_text, entity_label in entities:
                if not self.graph.has_node(entity_text):
                    self.graph.add_node(entity_text, label=entity_label, count=1)
                else:
                    self.graph.nodes[entity_text]['count'] += 1
            
            # Add edges for co-occurring entities in same chunk
            for i, entity1 in enumerate(unique_entities):
                for entity2 in unique_entities[i + 1:]:
                    if self.graph.has_edge(entity1, entity2):
                        self.graph[entity1][entity2]['weight'] += 1
                    else:
                        self.graph.add_edge(entity1, entity2, weight=1)
        
        return self.graph
    
    def detect_communities(self) -> Dict[int, Set[str]]:
        """
        Detect communities in the graph using Louvain algorithm.
        
        Returns:
            Dict mapping community_id -> set of entity names.
        """
        if self.graph.number_of_nodes() == 0:
            return {}
        
        try:
            import community as community_louvain
        except ImportError:
            raise ImportError(
                "python-louvain is required. Install with: pip install python-louvain"
            )
        
        # Run Louvain community detection
        partition = community_louvain.best_partition(self.graph)
        
        # Group entities by community
        self.communities = defaultdict(set)
        for entity, community_id in partition.items():
            self.communities[community_id].add(entity)
        
        # Add community info to nodes
        for entity, community_id in partition.items():
            self.graph.nodes[entity]['community'] = community_id
        
        return dict(self.communities)
    
    def _call_ollama(self, prompt: str) -> str:
        """Call Ollama API for text generation."""
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "num_predict": 200
                    }
                },
                timeout=60
            )
            response.raise_for_status()
            return response.json().get("response", "")
        except Exception as e:
            print(f"Ollama API error: {e}")
            return f"Community containing entities: {', '.join(list(self.communities.get(0, set()))[:5])}"
    
    def generate_community_summaries(self, max_communities: int = 50) -> Dict[int, str]:
        """
        Generate textual summaries for each community using Ollama.
        Limits to top N communities by size for efficiency.
        
        Args:
            max_communities: Maximum number of communities to generate summaries for.
        
        Returns:
            Dict mapping community_id -> summary text.
        """
        self.community_summaries = {}
        
        # Sort communities by size (largest first) and limit
        sorted_communities = sorted(
            self.communities.items(), 
            key=lambda x: len(x[1]), 
            reverse=True
        )[:max_communities]
        
        for community_id, entities in tqdm(sorted_communities, desc="Generating summaries"):
            # Get sample chunks from this community
            community_chunks = set()
            for entity in list(entities)[:10]:  # Limit to avoid too many
                for chunk_idx in self.entity_to_chunks.get(entity, []):
                    community_chunks.add(chunk_idx)
            
            # Get actual chunk text (limited)
            sample_text = ""
            for chunk_idx in list(community_chunks)[:3]:
                if chunk_idx < len(self.chunks):
                    sample_text += self.chunks[chunk_idx][:500] + "\n"
            
            # Generate summary using Ollama
            entity_list = ", ".join(list(entities)[:15])
            prompt = f"""Analyze and summarize the following text cluster in detail.

Key entities: {entity_list}

Sample text:
{sample_text[:1500]}

INSTRUCTIONS: Summarize the KEY ARGUMENTS and SPECIFIC OPINIONS expressed. Capture PROPER NOUNS, dates, and references. Focus on Dr. Ambedkar's specific views. DO NOT be vague - include concrete details. Write 2-3 sentences."""
            
            summary = self._call_ollama(prompt)
            self.community_summaries[community_id] = summary.strip()
        
        return self.community_summaries
    
    def get_metadata(self) -> Dict:
        """Get complete metadata about the knowledge graph."""
        return {
            'entity_to_chunks': dict(self.entity_to_chunks),
            'chunk_to_entities': dict(self.chunk_to_entities),
            'communities': {k: list(v) for k, v in self.communities.items()},
            'community_summaries': self.community_summaries,
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'num_communities': len(self.communities),
            'num_chunks': len(self.chunks)
        }


def build_knowledge_graph(
    chunks: List[str],
    spacy_model: str = "en_core_web_sm",
    ollama_model: str = "mistral"
) -> Tuple[nx.Graph, Dict]:
    """
    Build a complete knowledge graph with communities from chunks.
    
    Args:
        chunks: List of text chunks to process.
        spacy_model: spaCy model name.
        ollama_model: Ollama model for summaries.
        
    Returns:
        Tuple of (graph, metadata) where metadata includes:
        - entity_to_chunks: entity -> chunk indices
        - communities: community_id -> entity set
        - community_summaries: community_id -> summary text
    """
    builder = KnowledgeGraphBuilder(
        spacy_model=spacy_model,
        ollama_model=ollama_model
    )
    
    print("Building knowledge graph...")
    graph = builder.build_graph(chunks)
    print(f"  - Extracted {graph.number_of_nodes()} entities")
    print(f"  - Created {graph.number_of_edges()} relationships")
    
    print("Detecting communities...")
    communities = builder.detect_communities()
    print(f"  - Found {len(communities)} communities")
    
    print("Generating community summaries...")
    summaries = builder.generate_community_summaries()
    print(f"  - Generated {len(summaries)} summaries")
    
    metadata = builder.get_metadata()
    metadata['chunks'] = chunks  # Store chunks for retrieval
    
    return graph, metadata


def save_knowledge_graph(
    graph: nx.Graph,
    metadata: Dict,
    graph_path: str = "data/knowledge_graph.pkl",
    metadata_path: str = "data/graph_metadata.pkl"
) -> None:
    """Save knowledge graph and metadata to disk."""
    os.makedirs(os.path.dirname(graph_path), exist_ok=True)
    
    with open(graph_path, 'wb') as f:
        pickle.dump(graph, f)
    
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"Saved graph to {graph_path}")
    print(f"Saved metadata to {metadata_path}")


def load_knowledge_graph(
    graph_path: str = "data/knowledge_graph.pkl",
    metadata_path: str = "data/graph_metadata.pkl"
) -> Tuple[nx.Graph, Dict]:
    """Load knowledge graph and metadata from disk."""
    with open(graph_path, 'rb') as f:
        graph = pickle.load(f)
    
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    
    return graph, metadata
