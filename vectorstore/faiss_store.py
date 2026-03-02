# vectorstore/faiss_store.py

import faiss
import numpy as np
import os
import pickle


class FAISSStore:

    def __init__(self, dimension, index_dir="faiss_index"):
        self.dimension = dimension
        self.index_dir = index_dir
        self.index_path = os.path.join(index_dir, "index.faiss")
        self.meta_path = os.path.join(index_dir, "documents.pkl")

        os.makedirs(index_dir, exist_ok=True)

        # Cosine similarity via Inner Product (vectors must be normalized)
        self.index = faiss.IndexHNSWFlat(dimension, 64)
        self.index.hnsw.efConstruction = 200
        self.index.hnsw.efSearch = 128

        self.documents = []

    # -----------------------------
    # ADD DOCUMENTS
    # -----------------------------
    def add(self, embeddings, docs):
        embeddings = np.array(embeddings).astype("float32")
        self.index.add(embeddings)
        self.documents.extend(docs)

    # -----------------------------
    # SEARCH
    # -----------------------------
    def search(self, query_embedding, top_k):
        query_embedding = np.array(query_embedding).astype("float32")
        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for i in indices[0]:
            if 0 <= i < len(self.documents):
                results.append(self.documents[i])

        return results

    # -----------------------------
    # SAVE INDEX
    # -----------------------------
    def save(self):
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.documents, f)

    # -----------------------------
    # LOAD INDEX
    # -----------------------------
    def load(self):
        if os.path.exists(self.index_path) and os.path.exists(self.meta_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "rb") as f:
                self.documents = pickle.load(f)
            return True
        return False