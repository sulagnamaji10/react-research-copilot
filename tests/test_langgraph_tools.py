import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.loaders.document_loader import DocumentLoader
from src.chunking.text_chunker import TextChunker
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.vectorstore.faiss_store import FAISSVectorStore
from src.retriever.retriever import Retriever

from src.tools.search_tool import search, set_retriever

loader = DocumentLoader("corpus")
documents = loader.load_documents()

chunker = TextChunker()
chunks = chunker.chunk_documents(documents)

generator = EmbeddingGenerator()
embeddings = generator.generate_embeddings(chunks)

store = FAISSVectorStore()
store.build_index(embeddings)

retriever = Retriever(store, generator, chunks)

set_retriever(retriever)

print(search.invoke({"query": "What is RAG?"}))