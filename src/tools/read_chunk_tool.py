from langchain_core.tools import tool

retriever = None


def set_retriever(r):
    global retriever
    retriever = r


@tool
def read_chunk(chunk_id: int) -> str:
    """
    Read a specific chunk by chunk ID.
    """

    doc = retriever.read_chunk(chunk_id)

    if doc is None:
        return "Chunk not found."

    return doc.text