# This script extracts text from PDFs, tracks page numbers, and creates FAISS (Vector) + BM25 (Keyword) indexes.

import os
import pickle
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever

DOCS_PATH = "documents"           
VECTOR_STORE_PATH = "vector_store/faiss_index"
BM25_PATH = "vector_store/bm25_retriever.pkl"


def ingest_documents():
    """
    Loads PDF documents, creates chunks,
    and saves FAISS vector store and BM25 index.
    Imported by main.py.
    """
    print("Starting ingestion...")

    # Load all PDFs from the documents
    if not os.path.exists(DOCS_PATH):
        os.makedirs(DOCS_PATH)
        print(f"'{DOCS_PATH}' folder not found. Created it. Please place your PDFs here.")
        return

    loader = PyPDFDirectoryLoader(DOCS_PATH)
    documents = loader.load()

    if not documents:
        print("No PDFs found. Please add PDFs to the 'documents/' folder and run /ingest again.")
        return

    print(f"Loaded {len(documents)} pages from PDFs.")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    chunks = splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    # embeddings and FAISS vector store
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    os.makedirs("vector_store", exist_ok=True)

    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(VECTOR_STORE_PATH)
    print(f"FAISS index saved to '{VECTOR_STORE_PATH}'.")

    # save BM25 (keyword) retriever
    print("Building keyword index...")
    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 5

    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25_retriever, f)
    print(f"BM25 index saved to '{BM25_PATH}'.")

    print("Ingestion complete! You can now use the /ask endpoint.")

if __name__ == "__main__":
    ingest_documents()