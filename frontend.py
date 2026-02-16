import streamlit as st
import requests

# Configuration
API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="AIRMAN AI Assistant", layout="wide", page_icon="✈️")

st.title("✈️ AIRMAN Aviation Assistant")
st.markdown("### Document-Driven RAG Chatbot")
st.markdown("This assistant answers questions strictly based on the provided aviation manuals using Hybrid Retrieval (Vector + Keyword).")

# Sidebar for Controls
with st.sidebar:
    st.header("⚙️ System Settings")
    
    # Debug Mode Checkbox
    debug_mode = st.checkbox("Enable Debug Mode (Show Retrieved Chunks)", value=False)
    
    st.divider()
    st.subheader("📚 Knowledge Base")
    
    st.info("Click below to process new PDFs added to the documents folder.")
    
    # Button Logic
    if st.button("📂 Ingest/Process Documents"):
        with st.spinner("Processing documents... Please wait, this may take a few moments."):
            try:
                response = requests.post(f"{API_URL}/ingest")
                
                if response.status_code == 200:
                    st.success("✅ Ingestion Completed Successfully! You can now ask questions.")
                    st.balloons() 
                else:
                    st.error(f"Error: {response.text}")
            except Exception as e:
                st.error(f"Connection failed: {e}")
                st.warning("Ensure that 'uvicorn app.main:app' is running.")

# Chat Interface State
if "messages" not in st.session_state:
    st.session_state.messages = []

# previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input Handling
if prompt := st.chat_input("Ask an aviation question (e.g., What are VFR minimums?)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Assistant response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            with st.spinner("Analyzing flight manuals..."):
                payload = {"question": prompt, "debug": debug_mode}
                response = requests.post(f"{API_URL}/ask", json=payload)
                
                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "No answer found.")
                    citations = data.get("citations", [])
                    chunks = data.get("retrieved_chunks", [])
                    
                    # Formatting
                    full_response += f"{answer}\n\n"
                    
                    if citations:
                        full_response += "---\n**📚 Citations / Sources:**\n"
                        for cite in citations:
                            full_response += f"- {cite}\n"
                    
                    if debug_mode and chunks:
                        full_response += "\n---\n**🛠️ Retrieved Context (Debug View):**\n"
                        for i, chunk in enumerate(chunks):
                            source = chunk.get('source', 'Unknown')
                            text = chunk.get('text', '')[:400]
                            full_response += f"**Chunk {i+1} ({source}):**\n> {text}...\n\n"
                            
                    message_placeholder.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
                else:
                    message_placeholder.error(f"Error {response.status_code}: {response.text}")
        except Exception as e:
            message_placeholder.error(f"Connection Error: {e}")