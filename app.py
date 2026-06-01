import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import tempfile
import os

st.set_page_config(page_title="Resume RAG Bot")
st.title("📄 Resume RAG Bot - Working Demo")

uploaded_file = st.file_uploader("Upload Resume PDF", type="pdf")

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    
    with st.spinner("Building RAG..."):
        docs = PyPDFLoader(tmp_path).load()
        chunks = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50).split_documents(docs)
        st.success(f"✅ {len(chunks)} chunks created")
        
        db = FAISS.from_documents(chunks, HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))
        st.success("✅ RAG Pipeline Ready")
    
    os.remove(tmp_path)
    
    question = st.text_input("Ask about your resume:", "What are my skills?")
    if question:
        results = db.similarity_search(question, k=3)
        st.subheader("Answer from Resume:")
        for doc in results:
            st.info(doc.page_content)