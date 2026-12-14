import os
import streamlit as st
from dotenv import load_dotenv
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

st.set_page_config(page_title="PDF Chatbot - Ask Your Book")
st.title("PDF Chatbot - Ask Your Book")
st.write("Upload your PDF, then ask any question from it!")

# 1. PDF Upload
uploaded_file = st.file_uploader("Upload your PDF here", type="pdf")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())
    st.success("PDF uploaded successfully!")

    # 2. Build RAG
    if "chain" not in st.session_state:
        loader = PyPDFLoader("temp.pdf")
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        documents = splitter.split_documents(docs)

        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        db = InMemoryVectorStore.from_documents(documents, embeddings)
        retriever = db.as_retriever()

        prompt = ChatPromptTemplate.from_template("""
        Answer only from the given document, do not use your own knowledge.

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
        st.success("AI is ready! Now ask your question.")

    # 3. Ask Question
    question = st.text_input("Enter your question:")

    if question:
        answer = st.session_state.chain.invoke(question)
        st.write("**Answer:**")
        st.write(answer)

        # 4. Show Source - Page Number + Line Number
        st.write("---")
        st.write("**Source - Check it yourself:**")

        source_docs = st.session_state.retriever.invoke(question)

        for doc in source_docs[:2]:
            page_no = doc.metadata.get("page", 0) + 1
            content = doc.page_content
            lines = content.split("\n")

            first_line = lines[0] if lines else ""
            line_no = 1
            for idx, line in enumerate(lines):
                if len(line.strip()) > 20:
                    first_line = line.strip()
                    line_no = idx + 1
                    break

            st.info(f"Page No. {page_no} | Line No. {line_no}")
            st.text(first_line[:300] + "...")
            st.caption(f"Full chunk is on Page {page_no}, check around this line.")
