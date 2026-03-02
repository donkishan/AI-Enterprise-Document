import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def mmr(query_embedding, doc_embeddings, documents, top_k=10, lambda_param=0.5):

    selected = []
    selected_docs = []

    similarities = cosine_similarity(query_embedding, doc_embeddings)[0]

    while len(selected) < top_k:

        if len(selected) == 0:
            idx = np.argmax(similarities)
            selected.append(idx)
            selected_docs.append(documents[idx])
        else:
            mmr_scores = []
            for i in range(len(documents)):
                if i in selected:
                    continue

                diversity = max(
                    cosine_similarity(
                        doc_embeddings[i].reshape(1, -1),
                        doc_embeddings[selected]
                    )[0]
                )

                score = lambda_param * similarities[i] - (1 - lambda_param) * diversity
                mmr_scores.append((i, score))

            idx = sorted(mmr_scores, key=lambda x: x[1], reverse=True)[0][0]
            selected.append(idx)
            selected_docs.append(documents[idx])

    return selected_docs