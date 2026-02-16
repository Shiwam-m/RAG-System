from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.rag import RAGChatbot
from app.ingest import ingest_documents
import os

app = FastAPI(title="AIRMAN Aviation RAG")

# Global Chatbot Instance
chatbot = None

class QueryRequest(BaseModel):
    question: str
    debug: bool = False

@app.get("/")
def read_root():
    return {"message": "AIRMAN Backend Running"}

@app.on_event("startup")
async def startup_event():
    global chatbot
    # Check index exists before loading
    if os.path.exists("vector_store/faiss_index"):
        try:
            chatbot = RAGChatbot()
            print("Chatbot loaded successfully.")
        except Exception as e:
            print(f"Error loading chatbot: {e}")
    else:
        print("Index not found. Please run /ingest first.")

@app.post("/ingest")
async def ingest_endpoint():
    """
    Triggers document ingestion synchronously.
    The UI will wait until this function finishes.
    """
    try:
        # Run ingestion (This takes time)
        ingest_documents()
        
        # Reload the chatbot with the new index immediately
        global chatbot
        chatbot = RAGChatbot()
        
        # Return success message ONLY after completion
        return {"message": "Ingestion complete! You can now ask questions."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.post("/ask")
async def ask_question(request: QueryRequest):
    global chatbot
    
    if not chatbot:
        try:
            chatbot = RAGChatbot()
        except:
            raise HTTPException(status_code=500, detail="System not initialized. Run /ingest first.")
    
    response = chatbot.ask(request.question)
    
    result = {
        "answer": response["answer"],
        "citations": response["citations"]
    }
    
    if request.debug:
        result["retrieved_chunks"] = response.get("debug_chunks", [])
        
    return result

@app.get("/health")
async def health_check():
    return {"status": "active", "model": "Hybrid RAG (Vector + BM25)"}