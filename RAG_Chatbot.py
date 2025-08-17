import streamlit as st

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import (ChatGoogleGenerativeAI,
                                    GoogleGenerativeAIEmbeddings)
from utilities.rag import RAG
from utilities.indexing import Index
rag = RAG()


def show_rag_chatbot():
    st.title("🤖 Chatbot Document Based")
    
    # File upload
    uploaded_file = st.file_uploader("Upload dokumen sebagai referensi", type=["txt", "pdf"])
    
    if uploaded_file:
        # Process document
        # text = uploaded_file.read().decode()
        index = Index(uploaded_file)
        index.chunk_text()
        index.save_index()
        
        # Chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
            
        for msg in st.session_state.messages:
            st.chat_message(msg["role"]).write(msg["content"])
            
        # Input user
        if prompt := st.chat_input("Apa pertanyaan Anda?"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            st.chat_message("user").write(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = rag.graph.invoke({"question": prompt})
                        if "answer" in response:
                            st.write(response["answer"])
                            st.session_state.messages.append({"role": "assistant", "content": response["answer"]})
                        else:
                            st.write("Maaf, tidak bisa menghasilkan jawaban, coba pertanyaan lain.")
                    except Exception as e:
                        st.error(f"Error: {e}")