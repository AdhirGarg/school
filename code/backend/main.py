import os
import time
import shutil
import uuid
from typing import Optional, List
from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse

from backend.ingest import process_pdf
from backend.agent import stream_tutor_pipeline, stream_mcq_more_info, IMAGE_OUTPUT_DIR
from backend.mcq_service import list_available_chapters, build_quiz, calculate_badge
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

class QuizRequest(BaseModel):
    file_ids: List[str]
    num_questions: int = 10
    shuffle: bool = True

class ScoreRequest(BaseModel):
    score: int
    total: int

class MoreInfoRequest(BaseModel):
    subject: str
    chapter: str = "all"
    question_text: str
    correct_answer: str

@app.post("/mcqs/more-info")
async def mcq_more_info(req: MoreInfoRequest):
    return StreamingResponse(
        stream_mcq_more_info(
            subject=req.subject,
            chapter=req.chapter,
            question_text=req.question_text,
            correct_answer=req.correct_answer
        ),
        media_type="text/event-stream"
    )

@app.get("/")
def health_check():
    return {"status": "running"}

# --- OPTION 1: MCQ & BADGE ENDPOINTS ---
@app.get("/mcqs/chapters")
def get_mcq_chapters():
    return {"chapters": list_available_chapters()}

@app.post("/mcqs/start")
def start_mcq_quiz(req: QuizRequest):
    questions = build_quiz(req.file_ids, req.num_questions, req.shuffle)
    return {"questions": questions, "count": len(questions)}

@app.post("/mcqs/grade")
def grade_mcq_quiz(req: ScoreRequest):
    return calculate_badge(req.score, req.total)

# --- OPTION 2: CHAPTER-SPECIFIC TEXTBOOK Q&A & INGESTION ---
@app.post("/upload")
async def upload_textbook(
    subject: str = Form(...),
    chapter: str = Form("Chapter 1"),
    file: UploadFile = File(...)
):
    req_start = time.perf_counter()
    logger.info(f"=== API POST /upload | Subject: {subject} | Chapter: {chapter} | File: {file.filename} ===")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    temp_path = os.path.join(TEMP_UPLOAD_DIR, f"{uuid.uuid4().hex}_{file.filename}")
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        chunks_added = process_pdf(
            file_path=temp_path,
            subject=subject,
            chapter=chapter,
            original_filename=file.filename
        )
        total_time = round(time.perf_counter() - req_start, 2)
        logger.info(f"=== END /upload | Indexed {chunks_added} chunks in {total_time}s ===\n")
        return {
            "status": "success",
            "filename": file.filename,
            "subject": subject,
            "chapter": chapter,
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
    chapter: str = Form("all"),
    question: str = Form(...),
    allow_web: bool = Form(True),
    force_diagram: bool = Form(False),
    image: Optional[UploadFile] = File(None)
):
    has_img = bool(image and image.filename)
    logger.info(f"=== API POST /ask | Subject: {subject} | Chapter: {chapter} | Web: {allow_web} | Image: {has_img} ===")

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
                chapter=chapter,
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
