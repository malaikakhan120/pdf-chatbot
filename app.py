import os
import hashlib
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

# Get API Key from Secrets first, then from .env
api_key = None
try:
    api_key = st.secrets.get("GOOGLE_API_KEY")
except:
    pass

if not api_key:
    api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    st.error("GOOGLE_API_KEY is missing. Please add it in Secrets.")
    st.stop()

os.environ["GOOGLE_API_KEY"] = api_key

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="PDF Chatbot - Ask Your Book")
st.title("PDF Chatbot - Ask Your Book")
st.write("Upload your PDF, then ask any question from it!")
st.caption("Supports large PDFs up to 500-600 pages.")

# 1. PDF Upload
uploaded_file = st.file_uploader("Upload your PDF here", type="pdf")

if uploaded_file:
    file_bytes = uploaded_file.read()
    file_hash = hashlib.md5(file_bytes).hexdigest()

    # Clear old data if a new file is uploaded
    if st.session_state.get("file_hash") != file_hash:
        for key in ["chain", "retriever", "page_texts", "file_hash"]:
            if key in st.session_state:
                del st.session_state[key]
        st.session_state.file_hash = file_hash
        with open("temp.pdf", "wb") as f:
            f.write(file_bytes)
        st.success("PDF uploaded successfully!")

    # 2. Build RAG with FAISS
    if "chain" not in st.session_state:
        with st.spinner("Reading your PDF, please wait..."):
            loader = PyPDFLoader("temp.pdf")
            docs = loader.load()

            st.info(f"Total Pages: {len(docs)}")

            # Save full page text to find position later
            page_texts = {}
            for d in docs:
                p = d.metadata.get("page", 0) + 1
                page_texts[p] = d.page_content

            # Chunk size 1000 for accurate answers
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            documents = splitter.split_documents(docs)

            embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

            # FAISS for large PDFs
            db = FAISS.from_documents(documents, embeddings)
            retriever = db.as_retriever(search_kwargs={"k": 4})

            prompt = ChatPromptTemplate.from_template("""
            Answer only from the given document, do not use your own knowledge.
            Give a short and exact answer.

            Document:
            {context}

            Question: {question}
            Answer:
            """)

            llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

            chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            st.session_state.chain = chain
            st.session_state.retriever = retriever
            st.session_state.page_texts = page_texts
            st.success("AI is ready! Now ask your question.")

    # 3. Ask Question
    question = st.text_input("Enter your question:")

    if question:
        with st.spinner("Finding your answer..."):
            answer = st.session_state.chain.invoke(question)
        st.write("**Answer:**")
        st.write(answer)

        # 4. Show Source - Only 1 Exact Page + Position
        st.write("---")
        st.write("**Source - Check it yourself:**")

        source_docs = st.session_state.retriever.invoke(question)

        # Show only the best 1 result
        if source_docs:
            doc = source_docs[0]
            page_no = doc.metadata.get("page", 0) + 1
            content = doc.page_content
            lines = content.split("\n")

            first_line = ""
            for line in lines:
                if len(line.strip()) > 20:
                    first_line = line.strip()
                    break

            # Find position in full page
            full_page_text = st.session_state.page_texts.get(page_no, "")
            full_lines = full_page_text.split("\n")
            total_lines = len(full_lines)

            line_no = 1
            search_text = first_line[:60]
            for idx, pline in enumerate(full_lines):
                if search_text and search_text in pline:
                    line_no = idx + 1
                    break

            # Calculate Position - Top / Middle / Bottom
            if total_lines == 0:
                position = "Top"
            else:
                percent = (line_no / total_lines) * 100
                if percent <= 33:
                    position = "Top"
                elif percent <= 66:
                    position = "Middle"
                else:
                    position = "Bottom"

            st.info(f"Page No. {page_no} | Position: {position} of the page")
            st.text(first_line[:300] + "...")
            st.caption(f"Check Page {page_no}, in the {position} part of the page.")
