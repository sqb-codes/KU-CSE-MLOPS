import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

DATA_PATH = Path("data/policies")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

def create_vector_store():
    documents = []

    # 1. Load policy documents
    for file_path in DATA_PATH.glob("*.txt"):
        loader = TextLoader(
            str(file_path),
            encoding="utf-8",
        )
        documents.extend(loader.load())

    # 2. Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

    chunks = splitter.split_documents(documents)

    # 3. Create embeddings
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 4. Create FAISS vector store
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def retrieve_documents(vector_store, question, top_k=3):
    # Retrieve relevant documents based on the question
    docs = vector_store.similarity_search(question, k=top_k)
    return docs


def get_context(vector_store, question):
    result = retrieve_documents(vector_store, question)
    context_parts = []
    sources = []
    for doc in result:
        source = os.path.basename(
            doc.metadata.get("source", "Unknown")
        )

        context_parts.append(
            f"Source: {source}\nContent: {doc.page_content}"
        )
        sources.append(source)

    context = "\n\n".join(context_parts)
    return context, list(set(sources))


# question = "What is the return policy for damaged products?"
# vector_store = create_vector_store()
# results = retrieve_documents(vector_store, question)
# for result in results:
#     print("Source:", result.metadata.get("source", "Unknown"))
#     print("Content:", result.page_content)
