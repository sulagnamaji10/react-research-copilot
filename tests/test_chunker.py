import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.loaders.document_loader import DocumentLoader
from src.chunking.text_chunker import TextChunker

loader = DocumentLoader("corpus")
documents = loader.load_documents()

chunker = TextChunker(
    chunk_size=500,
    chunk_overlap=100
)

chunks = chunker.chunk_documents(documents)

print(f"Total documents: {len(documents)}")
print(f"Total chunks: {len(chunks)}")

print("\nFirst Chunk Metadata:")
print(chunks[0].metadata)

print("\nFirst Chunk:\n")
print(chunks[0].text)