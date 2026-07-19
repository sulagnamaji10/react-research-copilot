from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.utils.document import Document


class TextChunker:

    def __init__(self, chunk_size=500, chunk_overlap=100):

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def chunk_documents(self, documents):

        chunks = []

        chunk_id = 0

        for document in documents:

            split_text = self.text_splitter.split_text(document.text)

            for i, chunk in enumerate(split_text):
                metadata = document.metadata.copy()

                metadata["chunk"] = i + 1
                metadata["chunk_id"] = chunk_id

                chunks.append(
                    Document(
                        text=chunk,
                        metadata=metadata
                    )
                )

                chunk_id += 1

        return chunks