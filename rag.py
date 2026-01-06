import streamlit as st
import os
import re
import fitz  # PyMuPDF
import numpy as np
from PIL import Image
from dotenv import load_dotenv

# LangChain & Gemini Imports
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# --- 1. Configuration & Setup ---
load_dotenv()
st.set_page_config(page_title="Advanced Doc Q&A", layout="wide")

# Note: PaddleOCR is optional - only needed for scanned documents
try:
    from paddleocr import PaddleOCR
    @st.cache_resource
    def get_ocr_model():
        return PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
    ocr = get_ocr_model()
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    st.sidebar.warning("⚠️ PaddleOCR not installed. OCR for scanned PDFs disabled.")

# --- 2. Core Processing Functions ---

def clean_text(text):
    """
    Choice: Rule-Based Cleaning
    Removes extra whitespace, messy OCR artifacts, and non-printable characters.
    """
    # Remove non-ascii characters (optional, depending on language)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    # Replace multiple newlines/spaces with single space
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_text_from_pdf(file_bytes):
    """
    Hybrid Extraction Logic:
    1. Try PyMuPDF (Fitz) for digital text.
    2. If a page has very little text, assume it's an image/scan -> Use PaddleOCR.
    """
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    full_text = []

    for page_num, page in enumerate(doc):
        # Try direct text extraction
        text = page.get_text()
        
        # Heuristic: If page has < 50 characters, it's likely a scan or image
        if len(text.strip()) < 50 and OCR_AVAILABLE:
            st.info(f"Page {page_num + 1} seems scanned. Using PaddleOCR...")
            
            # Convert page to image for OCR
            pix = page.get_pixmap()
            img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            
            # PaddleOCR extraction
            result = ocr.ocr(img_array, cls=True)
            text = ""
            if result[0]:
                txts = [line[1][0] for line in result[0]]
                text = " ".join(txts)
        
        full_text.append(text)
    
    return "\n".join(full_text)

def get_vector_store(text_content):
    """
    Builds the RAG System:
    1. Clean Data
    2. Chunk (Recursive)
    3. Embed (Gemini)
    4. Index (FAISS)
    """
    # 1. Clean
    cleaned_text = clean_text(text_content)
    
    # 2. Chunking Strategy: RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = text_splitter.split_text(cleaned_text)
    
    # Convert string chunks to Document objects for LangChain
    docs = [Document(page_content=t) for t in chunks]
    
    # 3. Embeddings: Google Gemini
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # 4. Vector Store: FAISS
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore

# --- 3. UI & Workflow ---

st.title("🧠 GenAI Document Analyst")
st.markdown("Stack: *Gemini + FAISS + RAG (MMR)*" + (" + PaddleOCR" if OCR_AVAILABLE else ""))

# Initialize Session State for Chat
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# Sidebar: Upload & Process
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")
    
    if uploaded_file and st.button("Process Document"):
        with st.spinner("Analyzing... (Embedding)"):
            try:
                # A. Extract
                raw_text = extract_text_from_pdf(uploaded_file.read())
                
                # B. Build Vector Store
                st.session_state.vector_store = get_vector_store(raw_text)
                st.session_state.chat_history = []  # Reset chat history
                
                st.success("Analysis Complete! Ask questions below.")
            except Exception as e:
                st.error(f"Error: {e}")

# Main Chat Interface
if st.session_state.vector_store:
    
    # Display Chat History
    for message in st.session_state.chat_history:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.write(message.content)

    # Chat Input
    user_input = st.chat_input("Ask about the document...")
    
    if user_input:
        # Add user message to UI immediately
        with st.chat_message("user"):
            st.write(user_input)

        # RAG Logic
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.3)
        
        # Retrieval: MMR (Maximal Marginal Relevance)
        retriever = st.session_state.vector_store.as_retriever(
            search_type="mmr", 
            search_kwargs={"k": 5, "fetch_k": 20} # Fetch 20, pick top 5 diverse chunks
        )
        
        # Get relevant documents
        relevant_docs = retriever.invoke(user_input)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        # Create prompt with chat history
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant that answers questions based on the provided context. Use the context to answer questions accurately. If the answer is not in the context, say so."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "Context: {context}\n\nQuestion: {question}")
        ])
        
        # Generate response
        with st.spinner("Thinking..."):
            chain = prompt | llm
            response = chain.invoke({
                "context": context,
                "question": user_input,
                "chat_history": st.session_state.chat_history
            })
            answer = response.content
            
        # Add AI response to UI
        with st.chat_message("assistant"):
            st.write(answer)
            
        # Update chat history
        st.session_state.chat_history.append(HumanMessage(content=user_input))
        st.session_state.chat_history.append(AIMessage(content=answer))

else:
    st.info("👈 Upload a document to begin.")
