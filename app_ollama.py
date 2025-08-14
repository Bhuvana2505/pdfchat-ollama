import PyPDF2
import streamlit as st
import tempfile
import requests
import json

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

# Function to query Ollama API
def query_ollama(question, context, model="llama3.2"):
    # Ollama API endpoint (default is localhost:11434)
    api_url = "http://localhost:11434/api/generate"
    
    # Construct the prompt with context and question
    prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer the question based only on the provided context."
    
    # Prepare the request payload
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    
    try:
        # Send request to Ollama API
        response = requests.post(api_url, json=payload)
        response.raise_for_status()  # Raise exception for HTTP errors
        
        # Parse the response
        result = response.json()
        return result.get("response", "Sorry, I couldn't generate a response.")
    except requests.exceptions.RequestException as e:
        return f"Error: {str(e)}. Make sure Ollama is running locally."

# Streamlit Interface
def main():
    # Page configuration and styles
    st.set_page_config(page_title="PDF Chatbot with Ollama 🤖", page_icon="📄", layout="wide")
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

    # Sidebar for document upload and model selection
    with st.sidebar:
        st.header("Your Documents 📂")
        pdf_files = st.file_uploader(
            "Upload your PDF here", type="pdf", accept_multiple_files=True
        )
        
        # Process button moved here - right after PDF upload
        if pdf_files:
            st.button("Process", key="process_button")
        
        st.header("Ollama Settings ⚙️")
        model_name = st.selectbox(
            "Select Ollama Model",
            options=["llama3.2"],
            index=0
        )

    # Main page title and introduction
    st.title("📄 PDF Chatbot with Ollama 🤖")
    st.markdown("---")
    
    # Information about Ollama
    with st.expander("ℹ️ About Ollama", expanded=False):
        st.markdown("""
        This app uses [Ollama](https://ollama.ai/) to run large language models locally on your machine.
        Make sure you have Ollama installed and running before using this app.
        
        To check if Ollama is running, open a terminal and type:
        ```
        ollama list
        ```
        
        If you don't have the selected model, you can pull it with:
        ```
        ollama pull [model_name]
        ```
        """)

    # Session state for conversation history
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []

    # PDF processing and text extraction
    if pdf_files:
        all_pdf_texts = ""
        for pdf_file in pdf_files:
            with st.spinner(f"Processing `{pdf_file.name}`..."):
                pdf_text = extract_text_from_pdf(pdf_file)
                all_pdf_texts += pdf_text
        st.success("📄 PDF extracted successfully! 🎉")

        # Store the extracted text in session state
        st.session_state.pdf_text = all_pdf_texts

    # Chat interface
    if pdf_files and "pdf_text" in st.session_state:
        st.markdown("### Ask a question about your document:")
        question = st.text_input("Type your question here:")

        if question:
            with st.spinner("Generating answer with Ollama..."):
                # Get the answer using Ollama
                answer = query_ollama(question, st.session_state.pdf_text, model=model_name)

            # Save the conversation to history
            st.session_state.conversation_history.append(f"**Q:** {question}")
            st.session_state.conversation_history.append(f"**A:** {answer}")

            # Display conversation history
            with st.expander("💬 Chat History", expanded=True):
                for item in st.session_state.conversation_history:
                    st.markdown(item)

        # Option to clear chat history
        if st.button("Clear Chat History"):
            st.session_state.conversation_history = []

if __name__ == "__main__":
    main()