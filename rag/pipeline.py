# from sentence_transformers import SentenceTransformer
# from config import EMBEDDING_MODEL
# from vectorstore.faiss_store import FAISSStore
# from rag.generator import Generator
# from rag.mmr import mmr
# from rag.reranker import Reranker
# import numpy as np

# class AdvancedRAGPipeline:

#     def __init__(self):
#         self.embedder = SentenceTransformer(EMBEDDING_MODEL)
#         self.vectorstore = None
#         self.generator = Generator()
        # self.reranker = Reranker()
    #     self.embeddings = None
    #     self.documents = None

    # def build_index(self, chunks):

    #     self.embeddings = self.embedder.encode(
    #         chunks,
    #         normalize_embeddings=True,
    #         convert_to_numpy=True
    #     )

    #     dim = self.embeddings.shape[1]
    #     self.vectorstore = FAISSStore(dim)
    #     self.vectorstore.add(self.embeddings, chunks)

    #     self.documents = chunks

    # def retrieve(self, question):

    #     query_embedding = self.embedder.encode(
    #         [question],
    #         normalize_embeddings=True,
    #         convert_to_numpy=True
    #     )

       
    #     initial_docs = self.vectorstore.search(query_embedding, top_k=30)

    #     mmr_docs = mmr(query_embedding, self.embeddings, self.documents, top_k=10)

    
    #     final_docs = self.reranker.rerank(question, mmr_docs, top_k=5)

    #     return final_docs
#     def retrieve(self, question):

#         query_embedding = self.embedder.encode(
#             [question],
#             normalize_embeddings=True,
#             convert_to_numpy=True
#         )


#         docs = self.vectorstore.search(query_embedding, top_k=5)

#         return docs

#     def answer(self, question):

#         contexts = self.retrieve(question)

#         context_text = "\n\n".join(contexts)

#         prompt = f"""
# Answer using ONLY the exact phrase from the context.
# Return only the short answer, not a full sentence.
# Do not explain.

# Context:
# {context_text}

# Question:
# {question}

# Answer:
# """

#         response = self.generator.generate(prompt)

#         return response, contexts
# rag/pipeline.py

from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, TOP_K
from vectorstore.faiss_store import FAISSStore
from rag.generator import Generator
from rag.mmr import mmr
import numpy as np


class RAGPipeline:

    def __init__(self, index_dir="faiss_index"):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.generator = Generator()

        self.index_dir = index_dir
        self.vectorstore = None
        self.embeddings = None
        self.documents = None

    # ----------------------------------
    # BUILD OR LOAD INDEX
    # ----------------------------------
    def build_index(self, chunks):

        print(f"Preparing index for {len(chunks)} documents...")

        # Create embedding to determine dimension
        test_embedding = self.embedder.encode(
            [chunks[0]],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        dim = test_embedding.shape[1]

        self.vectorstore = FAISSStore(
            dimension=dim,
            index_dir=self.index_dir
        )

        # If index exists → load
        if self.vectorstore.load():
            print("Loaded existing FAISS index.")
            self.documents = self.vectorstore.documents

            # IMPORTANT: re-encode documents for MMR support
            print("Re-encoding documents for MMR...")
            self.embeddings = self.embedder.encode(
                self.documents,
                normalize_embeddings=True,
                convert_to_numpy=True
            ).astype("float32")

            return

        # Otherwise build new index
        print("Encoding documents...")
        self.embeddings = self.embedder.encode(
            chunks,
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        print("Building new FAISS index...")
        self.vectorstore.add(self.embeddings, chunks)
        self.vectorstore.save()

        self.documents = chunks
        print("Index saved successfully.")

    # ----------------------------------
    # RETRIEVE
    # ----------------------------------
    def retrieve(self, question, top_k=TOP_K, use_mmr=False):

        query_embedding = self.embedder.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        # Step 1: ANN retrieval
        retrieved_docs = self.vectorstore.search(query_embedding, top_k)

        # Step 2: Optional MMR
        if use_mmr and self.embeddings is not None:
            retrieved_docs = mmr(
                query_embedding,
                self.embeddings,
                self.documents,
                top_k=top_k
            )

        return retrieved_docs

    # ----------------------------------
    # ANSWER
    # ----------------------------------
    def answer(self, question, top_k=TOP_K, use_mmr=False):

        contexts = self.retrieve(
            question,
            top_k=top_k,
            use_mmr=use_mmr
        )

        context_text = "\n\n".join(contexts)

        prompt = f"""
You are an extractive QA system.

Return ONLY the exact answer phrase from the context.
Do NOT return a full sentence.
Do NOT explain.
Do NOT add extra words.

If answer not found in context, return:
Answer not found

Context:
{context_text}

Question:
{question}

Answer:
"""

        response = self.generator.generate(prompt)

        # Clean output
        response = response.strip().replace("\n", "").strip()

        return response, contexts