
import os
import math
from typing import List, Optional
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import uuid
import textwrap
import PyPDF2

CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_data")
_emb_model = None
_client = None
_collection = None

def _get_client():
    global _client, _collection, _emb_model
    if _client is None:
        _client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=CHROMA_DIR))
        # collection name
        _collection = _client.get_or_create_collection(name="cerebro")
    if _emb_model is None:
        _emb_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _client, _collection, _emb_model

def _chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def ingest_document(user_id: str, doc_name: str, text: Optional[str] = None, file_path: Optional[str] = None):
    """
    Ingests a text or PDF file into chroma vector store.
    """
    client, collection, emb = _get_client()
    if file_path and not text:
        # try to extract text from pdf
        try:
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                pages = []
                for p in reader.pages:
                    pages.append(p.extract_text() or "")
                text = "\n".join(pages)
        except Exception as e:
            raise e
    if not text:
        raise ValueError("No text to ingest")
    chunks = _chunk_text(text)
    texts = [t.strip() for t in chunks if t.strip()]
    if not texts:
        return 0
    embeddings = emb.encode(texts).tolist()
    ids = [str(uuid.uuid4()) for _ in texts]
    metadatas = [{"user_id": user_id, "doc_name": doc_name, "chunk_index": i} for i in range(len(texts))]
    # upsert into chroma
    collection.add(ids=ids, metadatas=metadatas, documents=texts, embeddings=embeddings)
    # persist
    client.persist()
    return len(texts)

def retrieve_context(user_id: str, query: str, top_k: int = 3) -> str:
    client, collection, emb = _get_client()
    q_emb = emb.encode([query]).tolist()[0]
    results = collection.query(query_embeddings=[q_emb], n_results=top_k, where={"user_id": user_id})
    docs = []
    if results and "documents" in results and len(results["documents"])>0:
        for doc_list in results["documents"]:
            docs.extend(doc_list)
    return "\n\n".join(docs)
