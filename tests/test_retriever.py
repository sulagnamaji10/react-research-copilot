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

retriever = Retriever(
    store,
    generator,
    chunks
)

results = retriever.retrieve(
    "What is RAG?"
)

for doc in results:
    print(doc.metadata)
    print(doc.text[:300])
    print("-" * 60)