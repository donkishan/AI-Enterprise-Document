import json

def load_squad(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []
    qa_pairs = []

    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            documents.append(context)

            for qa in paragraph["qas"]:
                question = qa["question"]
                answer = qa["answers"][0]["text"]

                qa_pairs.append({
                    "question": question,
                    "answer": answer,
                    "context": context
                })

    return documents, qa_pairs