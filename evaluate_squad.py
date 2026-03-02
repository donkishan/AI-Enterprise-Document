import time
import json
import csv
from statistics import mean
from ingestion.squad_loader import load_squad
from rag.pipeline import AdvancedRAGPipeline
from evaluation.metrics import (
    exact_match,
    f1_score,
    retrieval_recall_at_k,
    hallucination_check
)
from evaluation.ragas_eval import run_ragas

# -----------------------------
# LOAD DATA
# -----------------------------
print("Loading SQuAD dataset...")
documents, qa_pairs = load_squad("data/squad/dev-v1.1.json")

print("Building RAG index...")
rag = AdvancedRAGPipeline()
rag.build_index(documents)

results = []
em_scores = []
f1_scores = []
latencies = []
retrieval_scores = []
hallucination_scores = []

# For RAGAS
questions_list = []
answers_list = []
contexts_list = []
gt_list = []

print("\nStarting Evaluation...\n")

for i, sample in enumerate(qa_pairs[:20]):  # adjust sample size if needed

    question = sample["question"]
    ground_truth = sample["answer"]

    start = time.time()
    prediction, contexts = rag.answer(question)
    end = time.time()

    latency = end - start

    # Metrics
    em = exact_match(prediction, ground_truth)
    f1 = f1_score(prediction, ground_truth)
    recall_k = retrieval_recall_at_k(contexts, ground_truth)
    hallucination = hallucination_check(prediction, contexts)

    # Store metrics
    em_scores.append(em)
    f1_scores.append(f1)
    latencies.append(latency)
    retrieval_scores.append(recall_k)
    hallucination_scores.append(hallucination)

    # RAGAS data
    questions_list.append(question)
    answers_list.append(prediction)
    contexts_list.append(contexts)
    gt_list.append(ground_truth)

    results.append({
        "question": question,
        "ground_truth": ground_truth,
        "prediction": prediction,
        "exact_match": em,
        "f1_score": f1,
        "retrieval_recall_at_k": recall_k,
        "hallucination": hallucination,
        "latency": latency
    })

    print(f"[{i+1}] EM={em} | F1={round(f1,2)} | Recall@K={recall_k} | Hallucination={hallucination}")

# -----------------------------
# BASIC SUMMARY
# -----------------------------
summary = {
    "Total Samples": len(em_scores),
    "Average EM": mean(em_scores),
    "Average F1": mean(f1_scores),
    "Retrieval Recall@K": mean(retrieval_scores),
    "Hallucination Rate": mean(hallucination_scores),
    "Average Latency": mean(latencies),
    "Min Latency": min(latencies),
    "Max Latency": max(latencies)
}

print("\n========== BASIC METRICS ==========")
for k, v in summary.items():
    print(f"{k}: {round(v,4) if isinstance(v, float) else v}")

# -----------------------------
# RAGAS EVALUATION
# -----------------------------
print("\nRunning RAGAS evaluation...")
ragas_result = run_ragas(
    questions_list,
    answers_list,
    contexts_list,
    gt_list
)

print("\n========== RAGAS METRICS ==========")
print(ragas_result)

# Add RAGAS to summary
summary["RAGAS"] = str(ragas_result)

# -----------------------------
# FAILURE ANALYSIS
# -----------------------------
failures = [r for r in results if r["exact_match"] == False]
print(f"\nTotal Failed Questions: {len(failures)}")

# -----------------------------
# SAVE JSON REPORT
# -----------------------------
with open("evaluation_report.json", "w", encoding="utf-8") as f:
    json.dump({
        "summary": summary,
        "failures": failures,
        "details": results
    }, f, indent=4)

# -----------------------------
# SAVE CSV REPORT
# -----------------------------
with open("evaluation_report.csv", "w", newline="", encoding="utf-8") as csvfile:
    fieldnames = [
        "question",
        "ground_truth",
        "prediction",
        "exact_match",
        "f1_score",
        "retrieval_recall_at_k",
        "hallucination",
        "latency"
    ]
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    for row in results:
        writer.writerow(row)

print("\nReports saved:")
print("✔ evaluation_report.json")
print("✔ evaluation_report.csv")