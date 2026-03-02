from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from datasets import Dataset

from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings

import os


def run_ragas(questions, answers, contexts, ground_truths):

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    })

    # 1️⃣ Use Groq as LLM
    llm = ChatOpenAI(
        model="llama-3.1-8b-instant",
        openai_api_key=os.getenv("GROQ_API_KEY"),
        openai_api_base="https://api.groq.com/openai/v1"
    )

    # 2️⃣ Explicitly provide embeddings (IMPORTANT)
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=llm,
        embeddings=embeddings   # <-- THIS is what fixes OpenAI call
    )

    return result