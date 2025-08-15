import PyPDF2
import streamlit as st
from huggingface_hub import login
from transformers import pipeline
import tempfile
import time
import os

# Hugging Face Token Authentication (use environment variable)
hf_token = os.getenv("HUGGINGFACE_TOKEN")
if hf_token:
    login(token=hf_token)
else:
    st.warning("⚠️ HUGGINGFACE_TOKEN environment variable not set. Some features may not work.")

# Function to extract text from the PDF
def extract_text_from_pdf(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name
        
    with open(tmp_file_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
    return text

# Load the Hugging Face QA model
qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

# Streamlit Interface
def main():
    # Page configuration and styles
    st.set_page_config(page_title="PDF Chatbot with Hugging Face 🤖", page_icon="📄", layout="wide")
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #20232a;
            color: #e0e0e0;
        }
        .sidebar .sidebar-content {
            background-color: #282c34;
        }
        .stTextInput input {
            background-color: #333333;
            color: white;
            border: 1px solid #444;
        }
        .stButton > button {
            background-color: #61dafb;
            color: black;
            border: none;
            padding: 10px;
            border-radius: 5px;
        }
        .stButton > button:hover {
            background-color: #21a1f1;
        }
        .stMarkdown {
            color: white;
        }
        .stExpander {
            border: 1px solid #444;
            background-color: #333;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar for document upload
    with st.sidebar:
        st.header("Your Documents 📂")
        pdf_files = st.file_uploader(
            "Upload your PDF here", type="pdf", accept_multiple_files=True
        )
        if pdf_files:
            st.button("Process", key="process_button")

    # Main page title and introduction
    st.title("📄 PDF Chatbot with Hugging Face 🤖")
    st.markdown("---")

    # Session state for conversation history
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []

    # PDF processing and vectorization
    if pdf_files:
        all_pdf_texts = ""
        for pdf_file in pdf_files:
            with st.spinner(f"Processing `{pdf_file.name}`..."):
                pdf_text = extract_text_from_pdf(pdf_file)
                all_pdf_texts += pdf_text
        st.success("📄 PDF extracted successfully! 🎉")

    # Chat interface
    if pdf_files:
        st.markdown("### Ask a question about your document:")
        question = st.text_input("Type your question here:")

        if question:
            # Get the answer using the QA pipeline
            answer = qa_pipeline(question=question, context=all_pdf_texts)

            # Save the conversation to history
            st.session_state.conversation_history.append(f"**Q:** {question}")
            st.session_state.conversation_history.append(f"**A:** {answer['answer']}")

            # Display conversation history
            with st.expander("💬 Chat History", expanded=True):
                for item in st.session_state.conversation_history:
                    st.markdown(item)

        # Option to clear chat history
        if st.button("Clear Chat History"):
            st.session_state.conversation_history = []

if __name__ == "__main__":
    main()
