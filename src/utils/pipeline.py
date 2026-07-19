from src.loaders.document_loader import DocumentLoader
from src.chunking.text_chunker import TextChunker
from src.embeddings.embedding_generator import EmbeddingGenerator
from src.vectorstore.faiss_store import FAISSVectorStore
from src.retriever.retriever import Retriever


def build_pipeline(corpus_path="corpus"):

    loader = DocumentLoader(corpus_path)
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

    return retriever