from langchain_core.tools import tool

retriever = None


def set_retriever(r):
    global retriever
    retriever = r


@tool
def open_file(filename: str) -> str:
    """
    Open a file from the corpus.
    """

    docs = retriever.open_file(filename)

    text = []

    for doc in docs:
        text.append(doc.text)

    return "\n\n".join(text)