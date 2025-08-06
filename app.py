import streamlit as st
import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain_community.llms import Ollama
# ---- Setup ----
CHROMA_DIR = "chroma_store"
UPLOADED_PDF = "uploaded.pdf"
# ---- Functions ----
def process_pdf(file_path):
    loader = PyMuPDFLoader(file_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma.from_documents(chunks, embedding_model, persist_directory=CHROMA_DIR)
    vectordb.persist()

def get_qa_chain():
    embedding_model = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)

    llm = Ollama(model="gemma:2b")  # Ensure Ollama is running and gemma:2b is pulled
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=vectordb.as_retriever())
    return qa_chain

# ---- Streamlit UI ----
st.set_page_config(page_title="RAG Q&A App", layout="wide")
st.title("📄 RAG-Based Document Question Answering")

uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

if uploaded_file is not None:
    with open(UPLOADED_PDF, "wb") as f:
        f.write(uploaded_file.read())
    st.success("PDF uploaded successfully! Processing...")

    process_pdf(UPLOADED_PDF)
    st.success("Document embedded and stored.")

    qa_chain = get_qa_chain()

    question = st.text_input("❓ Ask a question from the PDF:")

    if question:
        with st.spinner("Generating answer..."):
            answer = qa_chain.invoke({"query": question})
        st.markdown("### ✅ Answer")
        st.write(answer["result"])
