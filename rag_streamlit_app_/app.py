"""
Production Streamlit RAG Application
Features: Document upload, Q&A, chat history, source citations, analytics
"""

import streamlit as st
import os
from datetime import datetime
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv
import tempfile
from pathlib import Path

# Import our modules
from document_processor import DocumentProcessor
from rag_core import AdvancedRAG

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG Assistant - Document Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .source-card {
        background-color: #f0f2f6;
        padding: 0.5rem;
        border-radius: 0.3rem;
        margin: 0.2rem 0;
        font-size: 0.8rem;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .stButton button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_system" not in st.session_state:
    st.session_state.rag_system = None
if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False
if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []
if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = datetime.now().strftime("%Y%m%d_%H%M%S")
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar - Configuration and Document Management
with st.sidebar:
    st.title("RAG Configuration")
    
    # API Key input
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Get your API key from console.groq.com"
    )
    
    # Initialize RAG system
    if api_key and (st.session_state.rag_system is None):
        with st.spinner("Initializing RAG system..."):
            try:
                st.session_state.rag_system = AdvancedRAG(api_key=api_key)
                st.success("RAG System Initialized!")
            except Exception as e:
                st.error(f"Error initializing RAG: {e}")
    
    st.divider()
    
    # Document Upload Section
    st.subheader("Document Management")
    
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=['pdf', 'docx', 'txt', 'png', 'jpg', 'jpeg', 'py', 'md'],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT, Images (OCR), Python, Markdown"
    )
    
    if uploaded_files:
        if st.button("Process Documents", type="primary"):
            with st.spinner("Processing documents..."):
                processor = DocumentProcessor(
                    chunk_size=st.session_state.get("chunk_size", 500),
                    chunk_overlap=st.session_state.get("chunk_overlap", 50)
                )
                
                all_chunks = []
                for uploaded_file in uploaded_files:
                    # Save temporarily
                    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    # Process document
                    try:
                        chunks = processor.process_document(tmp_path)
                        all_chunks.extend(chunks)
                        st.session_state.uploaded_files.append(uploaded_file.name)
                    except Exception as e:
                        st.error(f"Error processing {uploaded_file.name}: {e}")
                    finally:
                        os.unlink(tmp_path)
                
                # Add to RAG system
                if all_chunks and st.session_state.rag_system:
                    num_chunks = st.session_state.rag_system.add_documents(all_chunks)
                    st.session_state.documents_loaded = True
                    st.success(f"Processed {len(uploaded_files)} files → {num_chunks} chunks created!")
                    
                    # Clear chat when new documents are loaded
                    st.session_state.messages = []
                    st.session_state.current_chat_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Show loaded documents
    if st.session_state.uploaded_files:
        st.subheader("Loaded Documents")
        for file in st.session_state.uploaded_files:
            st.caption(f"• {file}")
        
        if st.button("Clear Documents"):
            st.session_state.rag_system = None
            st.session_state.documents_loaded = False
            st.session_state.uploaded_files = []
            st.session_state.messages = []
            st.rerun()
    
    st.divider()
    
    # Advanced Settings
    with st.expander("Advanced Settings"):
        chunk_size = st.slider(
            "Chunk Size (tokens)",
            min_value=200,
            max_value=2000,
            value=500,
            step=50,
            help="Smaller chunks = more precise, larger chunks = more context"
        )
        st.session_state.chunk_size = chunk_size
        
        chunk_overlap = st.slider(
            "Chunk Overlap",
            min_value=0,
            max_value=200,
            value=50,
            step=10,
            help="Overlap between chunks to maintain context"
        )
        st.session_state.chunk_overlap = chunk_overlap
        
        top_k = st.slider(
            "Number of chunks to retrieve",
            min_value=1,
            max_value=10,
            value=5,
            help="More chunks = more context but slower"
        )
        st.session_state.top_k = top_k
        
        temperature = st.slider(
            "Temperature (creativity)",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.1,
            help="Lower = more factual, Higher = more creative"
        )
        st.session_state.temperature = temperature
        
        use_multi_query = st.checkbox(
            "Enable Multi-Query Retrieval",
            value=True,
            help="Generates multiple query variations for better retrieval (slower but more accurate)"
        )
        st.session_state.use_multi_query = use_multi_query
    
    # Statistics (if documents loaded)
    if st.session_state.rag_system and st.session_state.documents_loaded:
        st.divider()
        st.subheader("System Stats")
        
        stats = st.session_state.rag_system.get_collection_stats()
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Document Chunks", stats["total_chunks"])
            st.metric("Cache Hit Rate", f"{stats['cache_hit_rate']*100:.1f}%")
        with col2:
            st.metric("Total Queries", stats["total_queries"])
            st.metric("Avg Response Time", f"{stats['avg_generation_time_ms']:.0f}ms")
        
        if st.button("Clear Cache"):
            st.session_state.rag_system.clear_cache()
            st.success("Cache cleared!")

# Main content area
st.title("Grok RAG Assistant")
st.caption("Ask questions about your documents. The AI will answer based ONLY on the documents you've uploaded.")

# Document status indicator
if not st.session_state.documents_loaded:
    st.info("**No documents loaded yet!** Please upload documents in the sidebar to get started.")
elif st.session_state.rag_system:
    st.success(f"Ready! {len(st.session_state.uploaded_files)} document(s) loaded. Ask me anything about them.")

# Chat interface
chat_container = st.container()

with chat_container:
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources for assistant messages
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("View Sources"):
                    for i, source in enumerate(message["sources"]):
                        st.markdown(f"**Source {i+1}:** {source.get('source', 'Unknown')}")
                        if "score" in message and i < len(message.get("scores", [])):
                            st.caption(f"Relevance score: {message['scores'][i]:.2f}")
    
    # Chat input
    if st.session_state.documents_loaded and st.session_state.rag_system:
        if prompt := st.chat_input("Ask a question about your documents..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Searching documents..."):
                    try:
                        result = st.session_state.rag_system.query(
                            question=prompt,
                            use_multi_query=st.session_state.get("use_multi_query", True),
                            top_k=st.session_state.get("top_k", 5),
                            temperature=st.session_state.get("temperature", 0.3)
                        )
                        
                        # Display answer
                        st.markdown(result["answer"])
                        
                        # Display sources
                        if result["sources"]:
                            with st.expander("Sources"):
                                for i, source in enumerate(result["sources"]):
                                    source_name = source.get("source", f"Document {i+1}")
                                    score = result.get("scores", [0])[i] if i < len(result.get("scores", [])) else 0
                                    st.markdown(f"**{i+1}. {source_name}** (relevance: {score:.2f})")
                                    if i < len(result.get("documents", [])):
                                        st.caption(f"Excerpt: {result['documents'][i][:200]}...")
                        
                        # Add to chat history
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": result["answer"],
                            "sources": result["sources"],
                            "documents": result.get("documents", []),
                            "scores": result.get("scores", [])
                        })
                        
                    except Exception as e:
                        st.error(f"Error generating response: {e}")
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"Sorry, an error occurred: {e}"
                        })
    else:
        st.info("Please upload documents in the sidebar to start asking questions.")

# Footer
st.divider()
st.caption("Your documents are processed locally and not shared. Powered by Groq LLM API with hybrid search (Vector + BM25).")

# Analytics Dashboard (optional, in expander)
with st.expander("Analytics Dashboard"):
    if st.session_state.rag_system and st.session_state.documents_loaded:
        stats = st.session_state.rag_system.get_collection_stats()
        
        # Create metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Queries", stats["total_queries"])
        with col2:
            st.metric("Cache Efficiency", f"{stats['cache_hit_rate']*100:.1f}%")
        with col3:
            st.metric("Avg Retrieval", f"{stats['avg_retrieval_time_ms']:.0f}ms")
        with col4:
            st.metric("Avg Generation", f"{stats['avg_generation_time_ms']:.0f}ms")
        
        # Performance over time (if you track it)
        st.info("Performance analytics will appear here as you use the system.")
    else:
        st.info("Start asking questions to see analytics.")

# Run the app
if __name__ == "__main__":
    pass