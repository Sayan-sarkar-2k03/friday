from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
import os
import tempfile
from pdf2image import convert_from_path
import pytesseract
from PIL import Image

class RAGBackend:
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.vectorstore = None
        self.llm = ChatOllama(model="llama3.2", temperature=0.0)

    def _extract_with_ocr(self, pdf_path):
        """Fallback OCR for handwritten or scanned PDFs"""
        images = convert_from_path(pdf_path, dpi=300)
        text = ""
        for i, image in enumerate(images):
            page_text = pytesseract.image_to_string(image, lang='eng')
            text += f"\n--- Page {i+1} ---\n{page_text}"
        return text

    def process_documents(self, uploaded_files):
        """Process PDFs with normal extraction + OCR fallback"""
        all_chunks = []
        
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            try:
                # Try normal text extraction first
                loader = PyPDFLoader(tmp_path)
                docs = loader.load()
                extracted_text = " ".join([doc.page_content for doc in docs])
                
                # If very little text extracted → use OCR
                if len(extracted_text.strip()) < 100:   # Likely scanned/handwritten
                    print(f"Using OCR for: {uploaded_file.name}")
                    ocr_text = self._extract_with_ocr(tmp_path)
                    # Create document manually
                    from langchain_core.documents import Document
                    docs = [Document(page_content=ocr_text, metadata={"source": uploaded_file.name})]
                
                # Split into chunks
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )
                chunks = text_splitter.split_documents(docs)
                all_chunks.extend(chunks)

            finally:
                os.unlink(tmp_path)  # Clean up

        if not all_chunks:
            return False, "No content could be extracted from the documents."

        # Create vector store
        self.vectorstore = Chroma.from_documents(
            documents=all_chunks,
            embedding=self.embeddings,
            persist_directory="./chroma_db"
        )
        
        return True, f"✅ Processed {len(uploaded_files)} document(s) ({len(all_chunks)} chunks)"

    def get_answer(self, question: str):
        if self.vectorstore is None:
            return "Please upload and process documents first."

        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])

        prompt_template = ChatPromptTemplate.from_template(
            """Answer the question in a natural, clear, and helpful way.
            Use only the information from the context below.
            If the information is not available, say "I don't know."

            Context: {context}
            Question: {question}
            Answer:"""
        )

        chain = prompt_template | self.llm
        response = chain.invoke({"context": context, "question": question})
        return response.content