"""
Search Engines - Retrieval Equations Implementation (Paper Compliant)
SemRAG Architecture

Implements:
- Equation 4: Local Graph Search (entity-based chunk retrieval)
- Equation 5: Global Graph Search (community summary retrieval)

PAPER COMPLIANCE:
- Equation 4: sim(g, v) > τ_d - Filters chunks based on similarity to ENTITY (v), not query
"""

import os
from typing import List, Dict, Tuple, Optional
import numpy as np
import networkx as nx
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import torch
from tqdm import tqdm


class SearchEngine:
    """
    Unified search engine implementing both local and global graph search.
    
    PAPER COMPLIANCE:
    - Local Search (Eq 4): sim(g, v) > τ_d - chunk-entity similarity
    - Global Search (Eq 5): Search community summaries for high-level context.
    """
    
    def __init__(
        self,
        graph: nx.Graph,
        metadata: Dict,
        chroma_path: str = "data/chroma_db",
        community_collection: str = "community_summaries",
        chunks_collection: str = "chunks",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ):
        """
        Initialize the search engine.
        
        Args:
            graph: NetworkX knowledge graph.
            metadata: Graph metadata including entity_to_chunks and communities.
            chroma_path: Path to ChromaDB persistence.
            community_collection: Collection name for community summaries.
            chunks_collection: Collection name for text chunks.
            model_name: Sentence transformer model.
        """
        self.graph = graph
        self.metadata = metadata
        self.chunks = metadata.get('chunks', [])
        self.entity_to_chunks = metadata.get('entity_to_chunks', {})
        self.communities = metadata.get('communities', {})
        self.community_summaries = metadata.get('community_summaries', {})
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=self.device)
        
        # Pre-compute entity embeddings for efficient search
        self._entity_embeddings = {}
        self._compute_entity_embeddings()
        
        # Pre-compute chunk embeddings for Equation 4 compliance
        self._chunk_embeddings = {}
        self._compute_chunk_embeddings()
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.community_collection_name = community_collection
        self.chunks_collection_name = chunks_collection
        
        # Setup collections
        self._setup_collections()
    
    def _compute_entity_embeddings(self):
        """Pre-compute embeddings for all entities."""
        entities = list(self.graph.nodes())
        if entities:
            embeddings = self.model.encode(
                entities, 
                convert_to_numpy=True,
                show_progress_bar=len(entities) > 100,
                batch_size=64
            )
            self._entity_embeddings = dict(zip(entities, embeddings))
    
    def _compute_chunk_embeddings(self):
        """Pre-compute embeddings for all chunks."""
        if self.chunks:
            embeddings = self.model.encode(
                self.chunks,
                convert_to_numpy=True,
                show_progress_bar=len(self.chunks) > 100,
                batch_size=64
            )
            self._chunk_embeddings = {i: emb for i, emb in enumerate(embeddings)}
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot_product / (norm1 * norm2)
    
    def _setup_collections(self):
        """Setup ChromaDB collections for chunks and community summaries."""
        try:
            self.chunks_coll = self.chroma_client.get_or_create_collection(
                name=self.chunks_collection_name,
                metadata={"description": "Text chunks for local search"}
            )
        except Exception:
            self.chunks_coll = self.chroma_client.create_collection(
                name=self.chunks_collection_name
            )
        
        try:
            self.community_coll = self.chroma_client.get_or_create_collection(
                name=self.community_collection_name,
                metadata={"description": "Community summaries for global search"}
            )
        except Exception:
            self.community_coll = self.chroma_client.create_collection(
                name=self.community_collection_name
            )
    
    def index_chunks(self):
        """Index all chunks into ChromaDB."""
        if not self.chunks:
            print("No chunks to index")
            return
        
        try:
            self.chroma_client.delete_collection(self.chunks_collection_name)
        except:
            pass
        
        self.chunks_coll = self.chroma_client.create_collection(
            name=self.chunks_collection_name
        )
        
        print(f"Embedding {len(self.chunks)} chunks for indexing...")
        embeddings = self.model.encode(
            self.chunks, 
            convert_to_numpy=True,
            show_progress_bar=True,
            batch_size=64
        )
        
        self.chunks_coll.add(
            ids=[f"chunk_{i}" for i in range(len(self.chunks))],
            embeddings=embeddings.tolist(),
            documents=self.chunks,
            metadatas=[{"chunk_idx": i} for i in range(len(self.chunks))]
        )
        print(f"Indexed {len(self.chunks)} chunks")
    
    def index_community_summaries(self):
        """Index community summaries into ChromaDB."""
        if not self.community_summaries:
            print("No community summaries to index")
            return
        
        try:
            self.chroma_client.delete_collection(self.community_collection_name)
        except:
            pass
        
        self.community_coll = self.chroma_client.create_collection(
            name=self.community_collection_name
        )
        
        summaries = list(self.community_summaries.values())
        community_ids = list(self.community_summaries.keys())
        
        embeddings = self.model.encode(summaries, convert_to_numpy=True)
        
        metadatas = []
        for cid in community_ids:
            entities = self.communities.get(cid, [])
            if isinstance(entities, set):
                entities = list(entities)
            metadatas.append({
                "community_id": cid,
                "entities": ", ".join(entities[:10])
            })
        
        self.community_coll.add(
            ids=[f"community_{cid}" for cid in community_ids],
            embeddings=embeddings.tolist(),
            documents=summaries,
            metadatas=metadatas
        )
        print(f"Indexed {len(summaries)} community summaries")
    
    def local_graph_search(
        self,
        query: str,
        k: int = 5,
        tau_e: float = 0.35,
        tau_d: float = 0.25
    ) -> List[Dict]:
        """
        Equation 4: Local Graph Search (PAPER COMPLIANT)
        
        PAPER EQUATION: sim(g, v) > τ_d
        Where g = chunk, v = entity
        
        Process:
        1. Embed query Q
        2. Find entities v where sim(Q, v) > τ_e
        3. For each matched entity v, get linked chunks g
        4. PAPER COMPLIANCE: Filter chunks where sim(g, v) > τ_d
           (similarity between chunk and ENTITY, not query!)
        5. Return top k chunks
        
        Args:
            query: Search query.
            k: Number of chunks to return.
            tau_e: Entity-query similarity threshold.
            tau_d: Chunk-entity similarity threshold (Equation 4).
            
        Returns:
            List of dicts with 'text', 'score', 'entities' keys.
        """
        # Step 1: Embed query
        query_embedding = self.model.encode(query, convert_to_numpy=True)
        query_lower = query.lower()  # For keyword matching
        
        # Step 2: Find matching entities where sim(Q, v) > tau_e
        # Add keyword boost for entities that appear literally in query
        matching_entities = []
        for entity, entity_emb in self._entity_embeddings.items():
            query_entity_sim = self._cosine_similarity(query_embedding, entity_emb)
            
            # KEYWORD BOOST: If entity appears in query text, boost score by 0.3
            # This ensures "sati" (in query) ranks higher than generic matches
            keyword_boost = 0.0
            if entity.lower() in query_lower:
                keyword_boost = 0.3
                
            boosted_score = query_entity_sim + keyword_boost
            
            if boosted_score > tau_e:
                matching_entities.append((entity, entity_emb, boosted_score))
        
        matching_entities.sort(key=lambda x: x[2], reverse=True)
        
        if not matching_entities:
            return self._direct_chunk_search(query, k, tau_d)
        
        # Step 3 & 4: For each entity, get linked chunks and filter by sim(chunk, entity)
        # PAPER COMPLIANCE: Equation 4 requires sim(g, v) > tau_d
        results = []
        seen_chunks = set()
        
        for entity, entity_emb, query_entity_score in matching_entities:
            chunk_indices = self.entity_to_chunks.get(entity, [])
            
            for chunk_idx in chunk_indices:
                if chunk_idx >= len(self.chunks) or chunk_idx in seen_chunks:
                    continue
                
                # Get chunk embedding (pre-computed)
                if chunk_idx not in self._chunk_embeddings:
                    chunk_text = self.chunks[chunk_idx]
                    chunk_emb = self.model.encode(chunk_text, convert_to_numpy=True)
                    self._chunk_embeddings[chunk_idx] = chunk_emb
                else:
                    chunk_emb = self._chunk_embeddings[chunk_idx]
                
                # PAPER COMPLIANCE: Equation 4 - sim(g, v) > tau_d
                # Calculate similarity between CHUNK (g) and ENTITY (v)
                chunk_entity_sim = self._cosine_similarity(chunk_emb, entity_emb)
                
                if chunk_entity_sim > tau_d:
                    seen_chunks.add(chunk_idx)
                    
                    # Also compute query relevance for ranking
                    chunk_query_sim = self._cosine_similarity(chunk_emb, query_embedding)
                    
                    results.append({
                        'text': self.chunks[chunk_idx],
                        'score': chunk_query_sim,  # Rank by query relevance
                        'chunk_entity_score': chunk_entity_sim,  # Equation 4 score
                        'chunk_idx': chunk_idx,
                        'entities': [entity],
                        'entity_scores': {entity: query_entity_score}
                    })
        
        # Merge results that have multiple entity matches
        merged_results = {}
        for r in results:
            idx = r['chunk_idx']
            if idx not in merged_results:
                merged_results[idx] = r
            else:
                # Merge entities for same chunk
                merged_results[idx]['entities'].extend(r['entities'])
                merged_results[idx]['entity_scores'].update(r['entity_scores'])
                # Keep max chunk_entity_score
                merged_results[idx]['chunk_entity_score'] = max(
                    merged_results[idx]['chunk_entity_score'],
                    r['chunk_entity_score']
                )
        
        results = list(merged_results.values())
        
        # Step 5: Calculate combined score and sort
        # Combined score = query_relevance + entity_specificity_boost
        # This ensures chunks with SPECIFIC entity matches (like "sati") rank higher
        # than chunks with GENERIC matches (like "hindu")
        for r in results:
            # Get max entity-query score (how specific the matched entity is to the query)
            max_entity_query_score = max(r['entity_scores'].values()) if r['entity_scores'] else 0
            
            # Combined score: weight entity specificity heavily
            # 40% chunk-query similarity + 60% entity-query specificity
            r['combined_score'] = 0.4 * r['score'] + 0.6 * max_entity_query_score
        
        results.sort(key=lambda x: x['combined_score'], reverse=True)
        
        return results[:k]
    
    def _direct_chunk_search(
        self,
        query: str,
        k: int,
        tau_d: float
    ) -> List[Dict]:
        """Fallback: Direct chunk search using ChromaDB."""
        try:
            results = self.chunks_coll.query(
                query_texts=[query],
                n_results=k
            )
            
            output = []
            if results and results['documents']:
                for i, doc in enumerate(results['documents'][0]):
                    distance = results['distances'][0][i] if results.get('distances') else 0
                    score = 1 - distance
                    if score > tau_d:
                        output.append({
                            'text': doc,
                            'score': score,
                            'chunk_entity_score': 0.0,
                            'chunk_idx': results['metadatas'][0][i].get('chunk_idx', -1),
                            'entities': []
                        })
            return output
        except Exception as e:
            print(f"Direct chunk search error: {e}")
            return []
    
    def global_graph_search(
        self,
        query: str,
        k: int = 3
    ) -> List[Dict]:
        """
        Equation 5: Global Graph Search
        
        1. Embed query Q
        2. Search community summaries in ChromaDB
        3. Return top k community summaries
        
        Args:
            query: Search query.
            k: Number of community summaries to return.
            
        Returns:
            List of dicts with 'summary', 'community_id', 'entities', 'score'.
        """
        try:
            results = self.community_coll.query(
                query_texts=[query],
                n_results=k
            )
            
            output = []
            if results and results['documents']:
                for i, doc in enumerate(results['documents'][0]):
                    distance = results['distances'][0][i] if results.get('distances') else 0
                    score = 1 - distance
                    metadata = results['metadatas'][0][i] if results.get('metadatas') else {}
                    
                    output.append({
                        'summary': doc,
                        'community_id': metadata.get('community_id', -1),
                        'entities': metadata.get('entities', ''),
                        'score': score
                    })
            return output
        except Exception as e:
            print(f"Global search error: {e}")
            return []


# Convenience functions with module-level state
_search_engine: Optional[SearchEngine] = None


def initialize_search_engine(
    graph: nx.Graph,
    metadata: Dict,
    chroma_path: str = "data/chroma_db"
) -> SearchEngine:
    """Initialize the module-level search engine."""
    global _search_engine
    _search_engine = SearchEngine(graph, metadata, chroma_path)
    return _search_engine


def get_search_engine() -> Optional[SearchEngine]:
    """Get the current search engine instance."""
    return _search_engine


def local_graph_search(
    query: str,
    k: int = 5,
    tau_e: float = 0.35,
    tau_d: float = 0.25
) -> List[Dict]:
    """
    Convenience function for local graph search.
    Requires prior call to initialize_search_engine().
    """
    if _search_engine is None:
        raise RuntimeError("Search engine not initialized. Call initialize_search_engine() first.")
    return _search_engine.local_graph_search(query, k, tau_e, tau_d)


def global_graph_search(query: str, k: int = 3) -> List[Dict]:
    """
    Convenience function for global graph search.
    Requires prior call to initialize_search_engine().
    """
    if _search_engine is None:
        raise RuntimeError("Search engine not initialized. Call initialize_search_engine() first.")
    return _search_engine.global_graph_search(query, k)
