# AIRMAN Aviation RAG Assistant ✈️

This is a Document-Driven AI Chatbot built for the AIRMAN Technical Assessment. It strictly answers questions based on provided aviation manuals using a **Hybrid RAG Pipeline (FAISS + BM25)**.

## 🚀 Features (Level 1 & Level 2 Implemented)
- **Strict Grounding:** Answers only from documents. Refuses unknown queries.
- **Hybrid Retrieval:** Uses Vector Search (FAISS) + Keyword Search (BM25) for better accuracy.
- **Citations:** Provides source document name and page numbers.
- **UI & API:** Includes a Streamlit Chat UI and FastAPI endpoints.
- **Local LLM:** Runs entirely locally using Ollama (Phi-3 Mini) for privacy and cost efficiency.

## 🛠️ Tech Stack
- **Language:** Python 3.10+
- **Backend:** FastAPI
- **Frontend:** Streamlit
- **RAG Framework:** LangChain (v0.3)
- **Embeddings:** HuggingFace (sentence-transformers)
- **Vector DB:** FAISS
- **LLM:** Ollama (Phi-3 Mini)

## 📂 Project Structure
- `app/`: Source code for API, Ingestion, and RAG logic.
- `documents/`: Aviation PDFs (Place your files here).
- `evaluation/`: Evaluation scripts and reports.
- `frontend.py`: Streamlit User Interface.

## ⚙️ How to Run Locally

```bash
### 1. Prerequisites
    Install [Ollama](https://ollama.com/)
    Pull the model:
    ollama pull phi3:mini

### 2. Install Dependencies
    pip install -r requirements.txt

### 3. Start the Backend (API)
    uvicorn app.main:app --reload
    Wait until the server starts.

### 4. Start the Frontend (UI)
    Open a new terminal and run
    streamlit run frontend.py

### 5. Usage
    Open the Streamlit URL (usually http://localhost:8501).
    Click "Ingest/Process Documents" in the sidebar to load PDFs.
    Start asking questions in the chat!

### 📊 Evaluation
    See evaluation/report.md for detailed metrics on 50 aviation questions, including hit-rate and faithfulness analysis.
    python evaluation/evaluate.py
