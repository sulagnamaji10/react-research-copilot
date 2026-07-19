class Retriever:

    def __init__(self, vector_store, embedding_generator, chunks):

        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
        self.chunks = chunks

        # Lookup by filename
        self.file_lookup = {}

        # Lookup by chunk_id
        self.chunk_lookup = {}

        self._build_lookup_tables()

    def _build_lookup_tables(self):

        for chunk in self.chunks:

            source = chunk.metadata["source"]
            chunk_id = chunk.metadata["chunk_id"]

            # File lookup
            if source not in self.file_lookup:
                self.file_lookup[source] = []

            self.file_lookup[source].append(chunk)

            # Chunk lookup
            self.chunk_lookup[chunk_id] = chunk

    def retrieve(self, query, k=5):

        query_embedding = self.embedding_generator.model.encode(query)

        distances, indices = self.vector_store.search(
            query_embedding,
            k
        )

        results = []

        for idx in indices:
            results.append(self.chunks[idx])

        return results

    def open_file(self, filename):

        return self.file_lookup.get(filename, [])

    def read_chunk(self, chunk_id):

        return self.chunk_lookup.get(chunk_id, None)