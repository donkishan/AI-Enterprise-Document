import re

def normalize(text):
    text = text.lower()
    text = re.sub(r"\W+", " ", text)
    return text.strip()

def exact_match(pred, truth):
    return normalize(pred) == normalize(truth)

def f1_score(pred, truth):
    pred_tokens = normalize(pred).split()
    truth_tokens = normalize(truth).split()

    common = set(pred_tokens) & set(truth_tokens)

    if not common:
        return 0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(truth_tokens)

    return 2 * (precision * recall) / (precision + recall)

def retrieval_recall_at_k(contexts, ground_truth):
    gt = ground_truth.lower()
    for c in contexts:
        if gt in c.lower():
            return 1
    return 0

def hallucination_check(prediction, contexts):
    combined = " ".join(contexts).lower()
    return 0 if prediction.lower() in combined else 1        