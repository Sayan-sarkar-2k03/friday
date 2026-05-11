import streamlit as st
from backend import RAGBackend

st.set_page_config(page_title="Document Chat", page_icon="📚", layout="wide")

st.title("📚 Personal Document Assistant")
st.caption("Upload PDFs and chat with your documents")

# Initialize backend
if "rag_backend" not in st.session_state:
    st.session_state.rag_backend = RAGBackend()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ====================== SIDEBAR ======================
with st.sidebar:
    st.header("📁 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload PDF files", 
        type="pdf", 
        accept_multiple_files=True,
        help="You can upload multiple PDFs"
    )
    
    if st.button("📥 Process Documents", type="primary"):
        if uploaded_files:
            with st.spinner("Processing your documents..."):
                success, message = st.session_state.rag_backend.process_documents(uploaded_files)
                if success:
                    st.success(message)
                else:
                    st.error(message)
        else:
            st.warning("Please upload at least one PDF file.")

# ====================== CHAT AREA ======================
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get response from backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.rag_backend.get_answer(prompt)
            st.markdown(response)
    
    # Add to history
    st.session_state.chat_history.append({"role": "assistant", "content": response})

# Optional: Clear chat button
if st.button("Clear Chat"):
    st.session_state.chat_history = []
    st.rerun()