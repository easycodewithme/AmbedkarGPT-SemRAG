# AmbedkarGPT - SemRAG Implementation

A Semantic RAG (Retrieval-Augmented Generation) system implementing the SemRAG research paper architecture for Q&A over Dr. B.R. Ambedkar's works.

## Demo

![Demo Screenshot](image.png)

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     SemRAG Pipeline                              │
├─────────────────────────────────────────────────────────────────┤
│  PDF Input → Semantic Chunking → Knowledge Graph → Retrieval    │
│                                                     ↓           │
│                                          Local + Global Search  │
│                                                     ↓           │
│                                          LLM Response Generation│
└─────────────────────────────────────────────────────────────────┘
```

## Paper Compliance

### Algorithm 1: Semantic Chunking
**File:** `src/chunking/semantic_chunker.py`

- Splits text into sentences
- Creates buffered sentences: `S^ = BufferMerge(S, buffer_size)` for context
- Embeds buffered sentences using `sentence-transformers/all-MiniLM-L6-v2`
- Calculates cosine distance between consecutive embeddings
- Merges or breaks based on threshold τ
- Enforces max 1024 tokens per chunk, sub-chunks of 128 tokens with overlap

### Knowledge Graph Construction
**File:** `src/graph/graph_builder.py`

- Entity extraction using spaCy NER (`en_core_web_sm`)
- Graph construction with NetworkX (nodes = entities, edges = co-occurrence)
- Community detection using Louvain algorithm (`python-louvain`)
- Community summaries generated via Ollama LLM

### Equation 4: Local Graph RAG Search
**File:** `src/retrieval/search_engines.py` → `local_graph_search()`

```
D_retrieved = Top_k({v ∈ V, g ∈ G | sim(v, Q+H) > τ_e ∧ sim(g, v) > τ_d})
```

- Finds entities matching query with similarity > τ_e
- Retrieves chunks linked to those entities
- Filters by chunk-entity similarity > τ_d (paper compliance)
- Returns top-k chunks ranked by combined score

### Equation 5: Global Graph RAG Search
**File:** `src/retrieval/search_engines.py` → `global_graph_search()`

```
D_retrieved = Top_k(⋃_{r ∈ R_Top-K(Q)} ⋃_{c_i ∈ C_r} (⋃_{p_j ∈ c_i} (p_j, score(p_j, Q))))
```

- Searches community summaries using vector similarity
- Returns top-k community reports for high-level context

### Response Generation
**File:** `src/llm/response.py`

- Combines local search results (specific facts) with global search (themes)
- Uses Ollama (Mistral) with structured prompt template
- Generates answers grounded in retrieved context

## Project Structure

```
ambedkargpt/
├── data/
│   ├── chroma_db/           # Vector store
│   ├── knowledge_graph.pkl  # Serialized graph
│   └── graph_metadata.pkl   # Graph metadata
├── src/
│   ├── chunking/
│   │   └── semantic_chunker.py   # Algorithm 1
│   ├── graph/
│   │   └── graph_builder.py      # KG construction + communities
│   ├── retrieval/
│   │   └── search_engines.py     # Equations 4 & 5
│   ├── llm/
│   │   └── response.py           # Answer generation
│   └── utils/
│       └── pdf_reader.py         # PDF extraction
├── tests/
│   └── verify_compliance.py      # Algorithm compliance tests
├── Ambedkar_book.pdf             # Source document
├── config.yaml                   # Hyperparameters
├── main.py                       # CLI application
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.9+
- Ollama with Mistral model installed
- 8GB+ RAM recommended

## Installation

```bash
# Clone repository
git clone <repository-url>
cd ambedkargpt

# Create virtual environment
conda create -n ambedkar-gpt python=3.10
conda activate ambedkar-gpt

# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Ensure Ollama is running with Mistral
ollama pull mistral
ollama serve
```

## Usage

### Build Pipeline (First Run)
```bash
python main.py --rebuild --source Ambedkar_book.pdf
```

### Ask Questions
```bash
# Single question
python main.py --question "What are Ambedkar's views on caste?"

# Interactive mode
python main.py

# Verbose mode (show sources)
python main.py --verbose
```

### CLI Options
| Option | Description |
|--------|-------------|
| `--source` | Path to source PDF/TXT (default: Ambedkar_book.pdf) |
| `--data-dir` | Directory for persistence (default: data) |
| `--rebuild` | Force rebuild pipeline from source |
| `--model` | Ollama model name (default: mistral) |
| `--threshold` | Semantic chunking threshold (default: 0.4) |
| `--question` | Single question mode |
| `--verbose` | Show detailed sources |

## Configuration

All hyperparameters are documented in `config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `threshold` | 0.6 | Semantic chunking threshold |
| `buffer_size` | 1 | Sentence buffer for context |
| `max_tokens` | 1024 | Max tokens per chunk |
| `tau_e` | 0.25 | Entity similarity threshold |
| `tau_d` | 0.20 | Chunk-entity similarity threshold |
| `local_k` | 30 | Number of local chunks retrieved |
| `global_k` | 3 | Number of community summaries |

## Sample Questions

```
1. What are Ambedkar's views on the caste system?
2. According to Ambedkar, why were the customs of Sati, enforced widowhood, and girl marriage created?
3. What does Ambedkar say about endogamy?
4. How does Ambedkar describe the relationship between caste and occupation?
```

## Tech Stack

- **Embeddings:** sentence-transformers (all-MiniLM-L6-v2)
- **NER:** spaCy (en_core_web_sm)
- **Graph:** NetworkX
- **Community Detection:** python-louvain
- **Vector Store:** ChromaDB
- **LLM:** Ollama (Mistral)
- **PDF Processing:** PyMuPDF

## Testing

```bash
# Run compliance verification
python tests/verify_compliance.py
```

## License

MIT License