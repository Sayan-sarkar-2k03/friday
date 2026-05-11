from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

# ====================== CONFIG ======================
embeddings = OllamaEmbeddings(model="nomic-embed-text")

llm = ChatOllama(
    model="llama3.2",        # Change to :3b for faster response
    temperature=0.0,
)

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ====================== NATURAL PROMPT ======================
prompt_template = """You are a helpful assistant. Answer the question in a natural, clear, and friendly way.

Use only the information from the context below. 
If the answer is not in the context, simply say: "I don't know. This information is not available in the documents."

Context:
{context}

Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(prompt_template)

# ====================== SIMPLE CHAT ======================
def ask(question: str):
    # Retrieve context
    docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Generate response
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})
    
    print("\n" + "="*70)
    print("🤖 ANSWER")
    print("="*70)
    print(response.content.strip())
    print("="*70)


# ====================== START CHAT ======================
print("✅ Clean Natural RAG Chat Ready!")
print("Ask any question. Type 'exit' to quit.\n")

while True:
    question = input("You: ")
    if question.lower() in ['exit', 'quit', 'bye', 'q']:
        print("👋 Goodbye!")
        break
    if question.strip() == "":
        continue
    
    ask(question)