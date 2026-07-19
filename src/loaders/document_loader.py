from pathlib import Path
from typing import List
import fitz

from src.utils.document import Document


class DocumentLoader:
    def __init__(self, corpus_path):
        self.corpus_path = Path(corpus_path)

    def load_markdown(self, file_path: Path) -> Document:
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()

        metadata = {
            "source": file_path.name,
            "type": "markdown"
        }

        return Document(text=text, metadata=metadata)

    def load_pdf(self, file_path: Path) -> List[Document]:
        documents = []

        pdf = fitz.open(file_path)

        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text()

            metadata = {
                "source": file_path.name,
                "page": page_number,
                "type": "pdf"
            }

            documents.append(
                Document(
                    text=text,
                    metadata=metadata
                )
            )

        pdf.close()

        return documents

    def load_documents(self) -> List[Document]:
        documents = []

        for file in self.corpus_path.iterdir():

            if file.suffix.lower() == ".md":
                documents.append(
                    self.load_markdown(file)
                )

            elif file.suffix.lower() == ".pdf":
                documents.extend(
                    self.load_pdf(file)
                )

            else:
                print(f"Skipping unsupported file: {file.name}")

        return documents