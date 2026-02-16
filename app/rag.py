# Level 1 (Strict Grounding) and Level 2 (Hybrid Search) implement 

import os
import pickle
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

VECTOR_STORE_PATH = "vector_store/faiss_index"
BM25_PATH = "vector_store/bm25_retriever.pkl"

class RAGChatbot:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        # self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.llm = ChatOllama(model="phi3:mini", temperature=0)
        self.retriever = self._initialize_retriever()

    def _initialize_retriever(self):
        if not os.path.exists(VECTOR_STORE_PATH):
            return None 
            
        vector_db = FAISS.load_local(VECTOR_STORE_PATH, self.embeddings, allow_dangerous_deserialization=True)
        faiss_retriever = vector_db.as_retriever(search_kwargs={"k": 5})

        if os.path.exists(BM25_PATH):
            with open(BM25_PATH, "rb") as f:
                bm25_retriever = pickle.load(f)
                bm25_retriever.k = 5
        else:
            return faiss_retriever 

        try:
            return EnsembleRetriever(
                retrievers=[bm25_retriever, faiss_retriever],
                weights=[0.5, 0.5]
            )
        except:
            return faiss_retriever

    def ask(self, query: str):
        if not self.retriever:
             return {"answer": "System is empty. Please upload documents via /ingest first.", "citations": []}

        docs = self.retriever.invoke(query)
        context_text = ""
        unique_sources = set()
        retrieved_chunks_debug = []

        for i, doc in enumerate(docs):
            source_info = f"{doc.metadata.get('source', 'doc')} (Page {doc.metadata.get('page', '?')})"
            chunk_text = f"[Source {i+1} - {source_info}]: {doc.page_content}"
            context_text += chunk_text + "\n\n"
            unique_sources.add(source_info)
            retrieved_chunks_debug.append({"text": doc.page_content, "source": source_info})

        system_template = """You are an expert Aviation Assistant. 
        Answer the user's question strictly using ONLY the context provided below.
        
        Rules:
        1. If the answer is found in the context, provide a clear answer and cite the Source ID (e.g., [Source 1]).
        2. If the answer is NOT in the context, you MUST respond exactly with: 
           "This information is not available in the provided document(s)."
        3. Do not make up information or use outside knowledge.
        
        Context:
        {context}
        """

        prompt = ChatPromptTemplate.from_messages([("system", system_template), ("human", "{question}")])
        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context_text, "question": query})

        return {
            "answer": answer,
            "citations": list(unique_sources) if "This information is not available" not in answer else [],
            "debug_chunks": retrieved_chunks_debug
        }