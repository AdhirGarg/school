import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from backend.logger import logger, log_time

CHROMA_DIR = "./chroma_db"
# Runs in Python RAM (~90MB), never evicts Ollama's LLM!
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def get_vectorstore():
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

@log_time("PDF Textbook Ingestion")
def process_pdf(file_path: str, subject: str, chapter: str, original_filename: str) -> int:
    t0 = time.perf_counter()
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    logger.info(f"   ├─ Loaded {len(docs)} pages from '{original_filename}' ({time.perf_counter() - t0:.2f}s)")

    for doc in docs:
        doc.metadata["subject"] = subject.strip().lower()
        doc.metadata["chapter"] = chapter.strip().lower()
        doc.metadata["source_file"] = original_filename
        doc.metadata["page_num"] = doc.metadata.get("page", 0) + 1

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    if not chunks:
        return 0

    t1 = time.perf_counter()
    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    logger.info(f"   └─ Embedded {len(chunks)} chunks & saved to ChromaDB ({time.perf_counter() - t1:.2f}s)")
    return len(chunks)
