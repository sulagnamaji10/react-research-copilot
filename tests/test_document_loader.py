import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.loaders.document_loader import DocumentLoader

loader = DocumentLoader("corpus")

documents = loader.load_documents()

print(f"\nTotal documents loaded: {len(documents)}\n")

for doc in documents:
    print(doc.metadata)
    print(doc.text[:100])
    print("-" * 60)