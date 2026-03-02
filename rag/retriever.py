from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, TOP_K

class Retriever:

    def __init__(self, vectorstore):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.vectorstore = vectorstore

    def retrieve(self, query):
        query_embedding = self.embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )
        return self.vectorstore.search(query_embedding, TOP_K)