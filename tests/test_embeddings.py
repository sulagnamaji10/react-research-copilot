import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.loaders.document_loader import DocumentLoader
from src.chunking.text_chunker import TextChunker
from src.embeddings.embedding_generator import EmbeddingGenerator

loader = DocumentLoader("corpus")
documents = loader.load_documents()

chunker = TextChunker()
chunks = chunker.chunk_documents(documents)

generator = EmbeddingGenerator()

embeddings = generator.generate_embeddings(chunks)

print("Total Chunks:", len(chunks))
print("Embedding Shape:", embeddings.shape)

print("\nFirst 10 values of first embedding:\n")
print(embeddings[0][:10])