import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import StreamlitChatMessageHistory

def get_pdf_text(pdfs):
    text = ""
    for pdf in pdfs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text() or ""
    return text

def get_text_chunks(text):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    return splitter.split_text(text)

def get_vectorstore(chunks):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings
    )

    return vectorstore

def get_rag_chain(vectorstore):
    llm = ChatGroq(model_name="llama-3.1-8b-instant")
    retriever = vectorstore.as_retriever()

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful AI assistant. Use the context to answer based on the provided documents."),
        ("placeholder", "{history}"),
        ("human", "{input}")
    ])

    rag_chain = (
        {
            "context": (lambda x: x["input"]) | retriever,
            "input": lambda x: x["input"],
            "history": lambda x: x.get("history", [])
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    message_history = StreamlitChatMessageHistory(key="chat_messages")

    return RunnableWithMessageHistory(
        rag_chain,
        lambda session_id: message_history,
        input_messages_key="input",
        history_messages_key="history",
    )

def main():
    load_dotenv()

    st.set_page_config(page_title="Chat-PDF-Pro", page_icon="📚")
    st.title("📚 Chat-PDF-Pro: Intelligent RAG with History")

    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None

    with st.sidebar:
        st.subheader("Upload Documents")

        pdf_docs = st.file_uploader(
            "Upload your PDFs",
            accept_multiple_files=True
        )

        if st.button("Process"):
            if not pdf_docs:
                st.warning("Upload at least one PDF.")
            else:
                with st.spinner("Processing..."):
                    raw_text = get_pdf_text(pdf_docs)
                    chunks = get_text_chunks(raw_text)
                    vectorstore = get_vectorstore(chunks)

                    st.session_state.rag_chain = get_rag_chain(vectorstore)

                    st.success("Documents processed successfully!")

        if st.button("Clear Memory"):
            if "chat_messages" in st.session_state:
                st.session_state.chat_messages = []
            st.success("Memory cleared!")

    if "chat_messages" in st.session_state:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg.type):
                st.markdown(msg.content)

    user_question = st.chat_input("Ask a question")

    if user_question and st.session_state.rag_chain:

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            response = st.session_state.rag_chain.invoke(
                {"input": user_question},
                config={"configurable": {"session_id": "default"}}
            )
            st.markdown(response)

if __name__ == "__main__":
    main()
