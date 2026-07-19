from langchain_core.tools import tool

retriever = None


def set_retriever(r):
    global retriever
    retriever = r


@tool
def search(query: str) -> str:
    """
    Search the corpus for information related to a query.
    """

    docs = retriever.retrieve(query,k=5)

    output = []

    for doc in docs:

        output.append(
            f"""
Source: {doc.metadata["source"]}
Chunk ID: {doc.metadata["chunk_id"]}

{doc.text}
"""
        )

    return "\n\n".join(output)