import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.loaders.document_loader import DocumentLoader
from src.chunking.text_chunker import TextChunker
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.vectorstore.faiss_store import FAISSVectorStore

loader = DocumentLoader("corpus")
documents = loader.load_documents()

chunker = TextChunker()
chunks = chunker.chunk_documents(documents)

generator = EmbeddingGenerator()
embeddings = generator.generate_embeddings(chunks)

vector_store = FAISSVectorStore()
vector_store.build_index(embeddings)

query = "What is chunking in RAG?"

query_embedding = generator.model.encode(query)

distances, indices = vector_store.search(query_embedding)

print("Top Results:\n")

for rank, idx in enumerate(indices):

    print(f"Rank {rank + 1}")
    print("Distance:", distances[rank])
    print("Metadata:", chunks[idx].metadata)
    print(chunks[idx].text[:300])
    print("-" * 60)