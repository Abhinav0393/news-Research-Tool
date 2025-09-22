import os
import streamlit as st
import pickle
import time

from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter

st.set_page_config(page_title="RockyBot News Analyzer", layout="wide")
st.title("📰 RockyBot: News Research Tool (Ollama + LangChain)")
st.sidebar.title("🔗 Enter News Article URLs")

# Collect URLs from the sidebar
urls = []
for i in range(3):
    url = st.sidebar.text_input(f"URL {i+1}")
    if url.strip():
        urls.append(url)

process_url_clicked = st.sidebar.button("📥 Process URLs")
file_path = "faiss_store_local.pkl"

main_placeholder = st.empty()

# Initialize Ollama model
llm = OllamaLLM(model="llama3", temperature=0.7)

# Process URLs and generate vectorstore
if process_url_clicked and urls:
    try:
        main_placeholder.text("🔄 Loading URLs...")
        loader = UnstructuredURLLoader(urls=urls)
        data = loader.load()

        main_placeholder.text("🔄 Splitting text...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800, chunk_overlap=50
        )
        docs = text_splitter.split_documents(data)

        main_placeholder.text("🔄 Generating Embeddings...")
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(docs, embeddings)

        with open(file_path, "wb") as f:
            pickle.dump(vectorstore, f)

        main_placeholder.success("✅ Processing Complete! Ask your question below.")
    except Exception as e:
        st.error(f"❌ Error while processing URLs: {e}")
elif process_url_clicked and not urls:
    st.warning("⚠️ Please enter at least one valid URL.")

# Ask questions
query = st.text_input("🔍 Ask your question about the articles:")

if query:
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            vectorstore = pickle.load(f)
        retriever = vectorstore.as_retriever()

        chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=retriever)
        try:
            result = chain.invoke({"question": query})

            st.header("📢 Answer")
            st.write(result["answer"])

            sources = result.get("sources", "")
            if sources:
                st.subheader("🔗 Sources:")
                for src in sources.split("\n"):
                    if src.strip():
                        st.write(f"- {src.strip()}")
        except Exception as e:
            st.error(f"❌ Error during question answering: {e}")
    else:
        st.warning("⚠️ Please process URLs before asking a question.")
