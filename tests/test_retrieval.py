import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.loaders.document_loader import DocumentLoader
from src.chunking.text_chunker import TextChunker
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.vectorstore.faiss_store import FAISSVectorStore
from src.retriever.retriever import Retriever

loader = DocumentLoader("corpus")
documents = loader.load_documents()

chunker = TextChunker()
chunks = chunker.chunk_documents(documents)

generator = EmbeddingGenerator()
embeddings = generator.generate_embeddings(chunks)

store = FAISSVectorStore()
store.build_index(embeddings)

retriever = Retriever(store, generator, chunks)

query = "What is Retrieval-Augmented Generation?"

results = retriever.retrieve(query, k=10)

print("=" * 80)
print(f"Query: {query}")
print("=" * 80)

for i, doc in enumerate(results, 1):
    print(f"\nResult {i}")
    print(f"Source : {doc.metadata['source']}")
    print(f"Chunk  : {doc.metadata['chunk_id']}")
    print("-" * 60)
    print(doc.text[:300])