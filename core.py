"""
Streamlit-based Chat application to chat with multiple PDFs using Groq and LLaMA 3.1.

This enhanced version includes:
- A real chat interface with message history.
- Session state management to preserve conversation.
- Customization options for model, temperature, and context length.
- Improved UI/UX with spinners, success messages, and better layout.
- Source document display for answers.
- A "Clear Conversation" feature.
"""
import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document
from langchain_groq import ChatGroq
from dotenv import load_dotenv

# --- Constants ---
PDF_FAISS_PATH = "faiss_index_pdf"

# --- Helper Functions ---

def get_pdf_text_and_metadata(pdf_docs):
    """Extracts text and metadata from a list of uploaded PDF files."""
    text = ""
    metadata = []
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for i, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += page_text
                # Store the content and the source (file name and page number)
                metadata.append({
                    "content": page_text,
                    "source": f"{pdf.name} (page {i+1})"
                })
    return text, metadata

def get_text_chunks(text, metadata):
    """Splits a long text into smaller chunks with their corresponding metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    # Use split_documents to keep metadata associated with each chunk
    docs = [Document(page_content=item['content'], metadata={"source": item['source']}) for item in metadata]
    return splitter.split_documents(docs)

def create_pdf_vector_store(doc_chunks):
    """Creates and saves a FAISS vector store from PDF document chunks."""
    if not doc_chunks:
        st.warning("No text extracted from PDFs. Cannot create vector store.")
        return
    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vector_store = FAISS.from_documents(doc_chunks, embedding=embeddings)
        vector_store.save_local(PDF_FAISS_PATH)
        st.session_state.vector_store_created = True
    except Exception as e:
        st.error(f"Failed to create vector store: {e}")
        st.session_state.vector_store_created = False

def get_conversational_chain(groq_api_key, model, temperature):
    """Creates the question-answering chain with a custom prompt and Groq LLM."""
    prompt_template = """
    You are a helpful assistant designed to answer questions based on a provided set of documents.
    Your goal is to provide accurate, concise, and context-aware answers.

    Follow these instructions:
    1.  **Analyze the Context:** Carefully read the provided context, which is extracted from the user's PDF documents.
    2.  **Answer the Question:** Formulate your answer based *only* on the information present in the context. Do not use any external knowledge.
    3.  **Be Direct:** Answer the user's question directly.
    4.  **No Information Case:** If the answer to the question cannot be found within the given context, you MUST respond with: "I don't have enough information to answer that based on the provided documents." Do not try to guess or create an answer.
    5.  **Include Chat History:** Use the provided chat history to understand the flow of the conversation and provide more relevant answers.

    ----------------
    CONTEXT:
    {context}
    ----------------
    CHAT HISTORY:
    {chat_history}
    ----------------
    QUESTION:
    {question}
    ----------------

    ANSWER:
    """

    llm = ChatGroq(
        temperature=temperature,
        groq_api_key=groq_api_key,
        model_name=model
    )

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "chat_history", "question"]
    )
    chain = load_qa_chain(llm, chain_type="stuff", prompt=prompt)
    return chain

def handle_user_input(user_question):
    """Handles the user's question by searching context and generating a response."""
    if not st.session_state.get("vector_store_created", False):
        st.warning("Please upload and process your PDF files first!")
        return

    # Add user question to chat history
    st.session_state.messages.append({"role": "user", "content": user_question})

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.spinner("Thinking..."):
        try:
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            pdf_db = FAISS.load_local(
                PDF_FAISS_PATH, embeddings, allow_dangerous_deserialization=True
            )
            context_docs = pdf_db.similarity_search(
                user_question, k=st.session_state.k_value
            )

            # Format chat history for the prompt
            chat_history_str = "\n".join(
                [f"{msg['role'].capitalize()}: {msg['content']}" for msg in st.session_state.messages[:-1]]
            )

            chain = get_conversational_chain(
                st.session_state.groq_api_key,
                st.session_state.model,
                st.session_state.temperature
            )

            response = chain(
                {
                    "input_documents": context_docs,
                    "chat_history": chat_history_str,
                    "question": user_question
                },
                return_only_outputs=True
            )
            answer = response["output_text"]

            # Display bot response
            with st.chat_message("assistant"):
                st.markdown(answer)
                # Display sources
                with st.expander("Show Sources"):
                    sources = {doc.metadata['source'] for doc in context_docs}
                    for source in sources:
                        st.markdown(f"- {source}")

            # Add bot response to chat history
            st.session_state.messages.append({"role": "assistant", "content": answer})

        except Exception as e:
            st.error(f"An error occurred: {e}")

# --- Streamlit App ---
def main():
    """The main function to run the Streamlit app."""
    load_dotenv()
    st.set_page_config(
        page_title="Chat with Multiple PDFs",
        page_icon="⚡️",
        layout="wide"
    )

    # --- Initialize Session State ---
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "vector_store_created" not in st.session_state:
        st.session_state.vector_store_created = False
    if "groq_api_key" not in st.session_state:
        st.session_state.groq_api_key = ""
    if "model" not in st.session_state:
        st.session_state.model = "llama-3.1-8b-instant"
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.1
    if "k_value" not in st.session_state:
        st.session_state.k_value = 5

    # --- Sidebar ---
    with st.sidebar:
        st.title("⚙️ Configuration")
        st.markdown("---")

        # API Key Input
        st.session_state.groq_api_key = st.text_input(
            "Enter Your Groq API Key:",
            type="password",
            help="Get your free API key from [GroqCloud](https://console.groq.com/keys)"
        )

        # Model Customization
        st.subheader("🤖 Model Settings")
        st.session_state.model = st.selectbox(
            "Choose a model",
            ["llama-3.1-8b-instant", "llama-3.1-70b-versatile", "llama3-8b-8192", "gemma-7b-it"],
            index=0
        )
        st.session_state.temperature = st.slider(
            "Temperature", min_value=0.0, max_value=1.0, value=0.1, step=0.05,
            help="Controls randomness. Lower values are more deterministic."
        )
        st.session_state.k_value = st.slider(
            "Number of Context Chunks (k)", min_value=1, max_value=10, value=5,
            help="How many relevant text chunks to fetch for context."
        )
        st.markdown("---")


        # PDF Uploader
        st.subheader("📄 PDF Uploader")
        pdf_docs = st.file_uploader(
            "Upload your PDF files here", accept_multiple_files=True, type="pdf"
        )
        if st.button("Submit & Process PDFs"):
            if not st.session_state.groq_api_key:
                st.warning("Please enter your Groq API key first!")
            elif pdf_docs:
                with st.spinner("Processing PDFs... This may take a moment."):
                    # Display uploaded file names
                    with st.expander("Uploaded Files", expanded=True):
                        for pdf in pdf_docs:
                            st.write(f"- {pdf.name}")

                    raw_text, metadata = get_pdf_text_and_metadata(pdf_docs)
                    if raw_text:
                        doc_chunks = get_text_chunks(raw_text, metadata)
                        create_pdf_vector_store(doc_chunks)
                        if st.session_state.vector_store_created:
                             st.success("✅ Processing Done! You can now ask questions.")
                    else:
                        st.warning("Could not extract any text from the uploaded PDFs.")
            else:
                st.warning("Please upload at least one PDF file!")

        # Clear Conversation Button
        st.markdown("---")
        if st.button("Clear Conversation"):
            st.session_state.messages = []
            st.rerun()

    # --- Main Chat Interface ---
    st.title("Chat with Multiple PDFs ⚡️")
    st.markdown(
        "Welcome! Upload your PDFs in the sidebar, and I'll answer your questions about them."
    )

    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    if user_question := st.chat_input("Ask a question from the uploaded PDF files:"):
        if not st.session_state.groq_api_key:
            st.error("Please enter your Groq API key in the sidebar to ask a question.")
        elif not st.session_state.vector_store_created:
             st.warning("You must submit and process your PDFs first.")
        else:
            handle_user_input(user_question)

if __name__ == "__main__":
    main()
