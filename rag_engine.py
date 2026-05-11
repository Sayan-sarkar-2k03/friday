import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
import os

# ====================== CONFIG ======================
DB_PATH = "./chroma_db"

print("🧹 Building Fresh Vector Database...")

# === Step 1: Delete old database completely ===
if os.path.exists(DB_PATH):
    shutil.rmtree(DB_PATH)
    print(f"🗑️  Old database deleted: {DB_PATH}")

# === Step 2: Load new documents ===
loader = PyPDFDirectoryLoader("docs/")
docs = loader.load()

print(f"📄 Loaded {len(docs)} PDF documents")

# === Step 3: Split into chunks ===
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(docs)

print(f"✂️  Created {len(chunks)} chunks")

# === Step 4: Create fresh vector store ===
embeddings = OllamaEmbeddings(model="nomic-embed-text")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_PATH
)

print("✅ Successfully built a NEW vector database!")
print(f"   Total chunks stored: {len(chunks)}")
print(f"   Location: {DB_PATH}")