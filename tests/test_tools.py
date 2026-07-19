import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.loaders.document_loader import DocumentLoader
from src.chunking.text_chunker import TextChunker
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.vectorstore.faiss_store import FAISSVectorStore
from src.retriever.retriever import Retriever

from src.tools.search_tool import SearchTool
from src.tools.open_file_tool import OpenFileTool
from src.tools.read_chunk_tool import ReadChunkTool

loader = DocumentLoader("corpus")
documents = loader.load_documents()

chunker = TextChunker()
chunks = chunker.chunk_documents(documents)

generator = EmbeddingGenerator()
embeddings = generator.generate_embeddings(chunks)

store = FAISSVectorStore()
store.build_index(embeddings)

retriever = Retriever(store, generator, chunks)

search_tool = SearchTool(retriever)
open_tool = OpenFileTool(retriever)
chunk_tool = ReadChunkTool(retriever)

print("=== Search Tool ===")
result = search_tool.run("What is RAG?")
print("Results:", len(result["results"]))

print("\n=== Open File Tool ===")
result = open_tool.run("12_rag.md")
print("Chunks:", len(result["results"]))

print("\n=== Read Chunk Tool ===")
result = chunk_tool.run(0)
print(result["result"].metadata)
print(result["result"].text[:150])