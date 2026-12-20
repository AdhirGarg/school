import os
import time
import shutil
import uuid
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse

from backend.ingest import process_pdf
from backend.agent import stream_tutor_pipeline, IMAGE_OUTPUT_DIR
from backend.logger import logger

app = FastAPI(title="Class 8 Agentic AI Tutor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

TEMP_UPLOAD_DIR = "./temp_uploads"
os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)
os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)

app.mount("/images", StaticFiles(directory=IMAGE_OUTPUT_DIR), name="images")

@app.get("/")
def health_check():
    return {"status": "running"}

@app.post("/upload")
async def upload_textbook(subject: str = Form(...), file: UploadFile = File(...)):
    req_start = time.perf_counter()
    logger.info(f"=== API POST /upload | Subject: {subject} | File: {file.filename} ===")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    temp_path = os.path.join(TEMP_UPLOAD_DIR, f"{uuid.uuid4().hex}_{file.filename}")
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        chunks_added = process_pdf(temp_path, subject, file.filename)
        total_time = round(time.perf_counter() - req_start, 2)
        logger.info(f"=== END /upload | Indexed {chunks_added} chunks in {total_time}s ===\n")
        return {
            "status": "success",
            "filename": file.filename,
            "subject": subject,
            "chunks_indexed": chunks_added,
            "processing_time_sec": total_time
        }
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/ask")
async def ask_question(
    request: Request,
    subject: str = Form(...),
    question: str = Form(...),
    allow_web: bool = Form(True),
    force_diagram: bool = Form(False),
    image: Optional[UploadFile] = File(None)
):
    has_img = bool(image and image.filename)
    logger.info(f"=== API POST /ask (STREAM) | Subject: {subject} | Web: {allow_web} | Image: {has_img} ===")

    temp_image_path = None
    if has_img:
        ext = os.path.splitext(image.filename)[1] or ".jpg"
        temp_image_path = os.path.abspath(os.path.join(TEMP_UPLOAD_DIR, f"query_{uuid.uuid4().hex}{ext}"))
        with open(temp_image_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)

    async def event_generator():
        try:
            async for chunk in stream_tutor_pipeline(
                subject=subject,
                raw_question=question,
                allow_web=allow_web,
                image_path=temp_image_path,
                force_diagram=force_diagram
            ):
                if await request.is_disconnected():
                    logger.warning("Client disconnected; stopping generation.")
                    break
                yield chunk
        finally:
            if temp_image_path and os.path.exists(temp_image_path):
                os.remove(temp_image_path)


    return StreamingResponse(event_generator(), media_type="text/event-stream")
