import os
import json
import time
from typing import List, Dict
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from rapidocr_onnxruntime import RapidOCR
from backend.logger import logger, log_time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
LABELS_FILE = os.path.join(BASE_DIR, "data", "labels.json")
FILES_REGISTRY = os.path.join(BASE_DIR, "data", "ingested_files.json")
os.makedirs(os.path.dirname(LABELS_FILE), exist_ok=True)

DEFAULT_LABELS = [
    "Class 8",
    "Class 9",
    "Science Textbook",
    "Science Previous Paper",
    "Geography Book"
]

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
ocr_engine = RapidOCR()

def get_vectorstore():
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

def get_saved_labels() -> List[str]:
    if not os.path.exists(LABELS_FILE):
        with open(LABELS_FILE, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_LABELS, f, indent=2)
        return list(DEFAULT_LABELS)
    try:
        with open(LABELS_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        return list(dict.fromkeys(DEFAULT_LABELS + saved))
    except Exception:
        return list(DEFAULT_LABELS)

def register_new_labels(labels: List[str]):
    existing = get_saved_labels()
    updated = list(dict.fromkeys(existing + [lbl.strip() for lbl in labels if lbl.strip()]))
    with open(LABELS_FILE, "w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2)

def get_ingested_files() -> List[Dict]:
    """Returns the list of all ingested PDFs and Images with their labels."""
    if not os.path.exists(FILES_REGISTRY):
        return []
    try:
        with open(FILES_REGISTRY, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

def _record_ingested_file(filename: str, file_type: str, labels: List[str], chunks_count: int):
    files = get_ingested_files()
    # Update existing entry if same filename is re-uploaded, otherwise append
    files = [f for f in files if f.get("filename") != filename]
    files.insert(0, {
        "filename": filename,
        "type": file_type,
        "labels": labels if labels else ["Unlabeled"],
        "chunks": chunks_count
    })
    with open(FILES_REGISTRY, "w", encoding="utf-8") as f:
        json.dump(files, f, indent=2)

@log_time("Document Ingestion (PDF / Image)")
def process_document(file_path: str, labels: List[str], original_filename: str) -> int:
    t0 = time.perf_counter()
    ext = os.path.splitext(original_filename)[1].lower()
    docs = []

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        file_type = "PDF"
    elif ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        result, _ = ocr_engine(file_path)
        extracted = "\n".join([line[1] for line in result]).strip() if result else ""
        if extracted:
            docs = [Document(page_content=extracted, metadata={"page": 0})]
        file_type = "Image"
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    logger.info(f"   ├─ Extracted {len(docs)} page(s) from {file_type} '{original_filename}' ({time.perf_counter() - t0:.2f}s)")

    clean_labels = [lbl.strip() for lbl in labels if lbl.strip()]
    if clean_labels:
        register_new_labels(clean_labels)
    labels_str = ", ".join(clean_labels) if clean_labels else "Unlabeled"

    for doc in docs:
        doc.metadata["labels"] = labels_str
        doc.metadata["source_file"] = original_filename
        doc.metadata["page_num"] = doc.metadata.get("page", 0) + 1

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    if not chunks:
        return 0

    t1 = time.perf_counter()
    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    _record_ingested_file(original_filename, file_type, clean_labels, len(chunks))
    logger.info(f"   └─ Embedded {len(chunks)} chunks with labels [{labels_str}] ({time.perf_counter() - t1:.2f}s)")
    return len(chunks)
