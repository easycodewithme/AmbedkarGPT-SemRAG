"""
Response Generation
SemRAG Architecture

Combines local and global search results to generate answers using Ollama.
"""

import requests
from typing import List, Dict, Optional


class ResponseGenerator:
    """
    Generates answers by combining local graph search and global community search.
    
    Uses Ollama for LLM inference with a strict prompt that only uses
    provided context.
    """
    
    def __init__(
        self,
        search_engine,
        ollama_model: str = "mistral",
        ollama_url: str = "http://localhost:11434"
    ):
        """
        Initialize the response generator.
        
        Args:
            search_engine: Initialized SearchEngine instance.
            ollama_model: Ollama model name.
            ollama_url: Ollama API URL.
        """
        self.search_engine = search_engine
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url
    
    def _call_ollama(self, prompt: str, temperature: float = 0.2) -> str:
        """Call Ollama API for text generation."""
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": 1024
                    }
                },
                timeout=120
            )
            response.raise_for_status()
            return response.json().get("response", "")
        except requests.exceptions.ConnectionError:
            return "Error: Could not connect to Ollama. Please ensure Ollama is running."
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def _format_local_context(self, local_results: List[Dict]) -> str:
        """Format local search results into context string."""
        if not local_results:
            return "No specific facts found from local search."
        
        context_parts = []
        for i, result in enumerate(local_results, 1):
            text = result.get('text', '')
            entities = result.get('entities', [])
            score = result.get('score', 0)
            
            entity_str = f" [Entities: {', '.join(entities[:5])}]" if entities else ""
            context_parts.append(f"[Fact {i}]{entity_str}\n{text}")
        
        return "\n\n".join(context_parts)
    
    def _format_global_context(self, global_results: List[Dict]) -> str:
        """Format global search results into context string."""
        if not global_results:
            return "No high-level themes found from global search."
        
        context_parts = []
        for i, result in enumerate(global_results, 1):
            summary = result.get('summary', '')
            entities = result.get('entities', '')
            
            entity_str = f" [Key topics: {entities}]" if entities else ""
            context_parts.append(f"[Theme {i}]{entity_str}\n{summary}")
        
        return "\n\n".join(context_parts)
    
    def generate_answer(
        self,
        query: str,
        local_k: int = 30,  # Increased from 5 - deeper retrieval for specific arguments
        global_k: int = 3,
        tau_e: float = 0.25,  # Relaxed from 0.5 - more permissive entity matching
        tau_d: float = 0.20   # Relaxed from 0.3 - more permissive chunk filtering
    ) -> Dict:
        """
        Generate an answer by combining local and global search.
        
        Process:
        1. Run local_graph_search for specific facts
        2. Run global_graph_search for high-level themes
        3. Combine into structured prompt
        4. Generate answer with Ollama
        
        Args:
            query: User question.
            local_k: Number of local chunks to retrieve.
            global_k: Number of community summaries to retrieve.
            tau_e: Entity similarity threshold for local search.
            tau_d: Document similarity threshold for local search.
            
        Returns:
            Dict with 'answer', 'local_context', 'global_context', 'sources'.
        """
        # Step 1: Local graph search for specific facts
        local_results = self.search_engine.local_graph_search(
            query, k=local_k, tau_e=tau_e, tau_d=tau_d
        )
        
        # Step 2: Global graph search for high-level themes
        global_results = self.search_engine.global_graph_search(query, k=global_k)
        
        # Step 3: Format contexts
        local_context = self._format_local_context(local_results)
        global_context = self._format_global_context(global_results)
        
        # Step 4: Build strict prompt
        prompt = f"""You are AmbedkarGPT, an expert assistant on Dr. B.R. Ambedkar's works and philosophy.

Context from Local Search (Specific Facts):
{local_context}

Context from Global Communities (High-Level Themes):
{global_context}

IMPORTANT: Answer the following question based ONLY on the context provided above.
If the answer is not in the context, say: "I don't have enough information to answer this based on the provided context."
Do not make up information or use knowledge outside the given context.

Question: {query}

Answer:"""
        
        # Step 5: Generate answer
        answer = self._call_ollama(prompt)
        
        return {
            'answer': answer.strip(),
            'query': query,
            'local_context': local_context,
            'global_context': global_context,
            'local_results': local_results,
            'global_results': global_results,
            'sources': {
                'local_chunks': len(local_results),
                'community_summaries': len(global_results)
            }
        }
    
    def ask(self, query: str) -> str:
        """Simple interface that returns just the answer string."""
        result = self.generate_answer(query)
        return result['answer']


# Module-level generator instance
_response_generator: Optional[ResponseGenerator] = None


def initialize_generator(
    search_engine,
    ollama_model: str = "mistral"
) -> ResponseGenerator:
    """Initialize the module-level response generator."""
    global _response_generator
    _response_generator = ResponseGenerator(search_engine, ollama_model)
    return _response_generator


def generate_answer(query: str, **kwargs) -> Dict:
    """
    Convenience function for answer generation.
    Requires prior call to initialize_generator().
    """
    if _response_generator is None:
        raise RuntimeError(
            "Response generator not initialized. Call initialize_generator() first."
        )
    return _response_generator.generate_answer(query, **kwargs)
