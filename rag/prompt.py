def build_prompt(contexts, question):

    context_text = "\n\n".join(contexts)

    return f"""
You are an enterprise AI assistant.

Answer ONLY using the provided context.
If answer is not present, say:
"Answer not found in document."

Context:
{context_text}

Question:
{question}

Answer:
"""