📄 Enterprise RAG Document QA System
🚀 Overview

This project is a production-ready Retrieval-Augmented Generation (RAG) system that enables users to upload PDF documents and query them using natural language.

It combines:

Dense vector retrieval (FAISS HNSW)

SentenceTransformer embeddings (BGE)

Optional MMR re-ranking

Groq LLM for generation

RAGAS evaluation metrics

Streamlit interactive UI

🏗 Architecture
User Query
    ↓
SentenceTransformer Embedding (BGE)
    ↓
FAISS HNSW Vector Search
    ↓
(Optional) MMR Diversification
    ↓
LLM (Groq - Llama 3)
    ↓
Extractive Answer
🧠 Features

Persistent FAISS index per document

Dynamic Top-K retrieval

Optional MMR re-ranking

Hallucination detection

Retrieval Recall@K metric

EM & F1 evaluation

RAGAS Faithfulness & Relevancy metrics

Streamlit Chat UI

Multi-document support (via hash-based indexing)

Confidence scoring

Latency tracking

📊 Evaluation Metrics

The system evaluates performance using:

Exact Match (EM)

F1 Score

Retrieval Recall@K

Hallucination Rate

RAGAS Faithfulness

RAGAS Answer Relevancy

Latency Analysis

Example performance:

Average EM: 0.85
Average F1: 0.94
Retrieval Recall@K: 0.95
Hallucination Rate: 0.10
RAGAS Faithfulness: 1.00
🛠 Tech Stack

Python

FAISS (HNSW)

SentenceTransformers (BGE)

Groq API (Llama 3)

Streamlit

RAGAS

NumPy

⚙️ Installation
1️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate   # Windows
2️⃣ Install Dependencies
pip install -r requirements.txt
3️⃣ Add Environment Variables

Create .env file:

GROQ_API_KEY=your_groq_api_key
▶️ Run Application
streamlit run app.py

Open in browser:

http://localhost:8501
📈 Run Evaluation
python evaluate_squad.py

This generates:

evaluation_report.json

evaluation_report.csv

🧩 Project Structure
ai_rag_system/
│
├── app.py
├── evaluate_squad.py
├── config.py
├── requirements.txt
│
├── ingestion/
├── vectorstore/
├── rag/
├── evaluation/
│
├── uploads/
├── indexes/
└── data/
🎯 Why This Project Matters

This project demonstrates:

End-to-end RAG system design

Vector database engineering

Retrieval optimization

LLM prompt control

Evaluation-driven development

Production-safe persistence

Modular ML architecture

🚀 Future Improvements

Hybrid Search (BM25 + Dense)

Cross-Encoder Re-ranking

Streaming Token Output

Deployment (AWS / Render / Railway)

Multi-document selection UI

Role-based query memory

👤 Author

Kishan H S
Machine Learning Engineer (Aspiring)