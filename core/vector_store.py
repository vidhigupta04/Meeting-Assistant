
import os
import chromadb

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ChromaDB storage location
CHROMA_DIR = os.path.join(BASE_DIR, "vector_db")

COLLECTION_NAME = "meeting_transcript"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# 1. Load embedding model
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )


# 2. Split transcript into chunks
def split_transcript(transcript: str):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(transcript)

    documents = [
        Document(
            page_content=chunk,
            metadata={"source": "meeting_transcript"}
        )
        for chunk in chunks
    ]

    return documents


# 3. Build vector store
def build_vector_store(transcript: str):

    documents = split_transcript(transcript)

    if not documents:
        raise ValueError("Transcript is empty. Cannot build vector store.")

    embeddings = get_embeddings()

    # Connect to persistent ChromaDB
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Remove old collection to avoid mixing previous videos
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    vector_store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )

    vector_store.add_documents(documents)

    print(f"Vector store created with {len(documents)} chunks")

    return vector_store


# 4. Load existing vector store
def load_vector_store():

    embeddings = get_embeddings()

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    vector_store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )

    return vector_store


# 5. Create retriever
def get_retriever(vector_store, k=4):

    return vector_store.as_retriever(
        search_kwargs={"k": k}
    )