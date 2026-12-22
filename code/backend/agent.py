import os
import io
import re
import json
import time
import uuid
import socket
import asyncio

import base64
from typing import Optional
from PIL import Image

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langchain_community.tools import DuckDuckGoSearchRun
from rapidocr_onnxruntime import RapidOCR

from backend.ingest import get_vectorstore
from backend.logger import logger

LLM_MODEL = "qwen2.5:3b"
VISION_MODEL = "moondream"
IMAGE_OUTPUT_DIR = "./generated_images"
os.makedirs(IMAGE_OUTPUT_DIR, exist_ok=True)

# Keep main LLM pinned in memory; unload vision model immediately after use (keep_alive=0)
main_llm = ChatOllama(model=LLM_MODEL, temperature=0.1, num_ctx=2048, keep_alive="30m")
fast_llm = ChatOllama(model=LLM_MODEL, temperature=0, num_ctx=1024, num_predict=40, keep_alive="30m", repeat_penalty=1.15)
short_llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0.1,
    num_ctx=768,
    num_predict=45,
    repeat_penalty=1.15,
    keep_alive="30m"
)

vision_llm = ChatOllama(
    model=VISION_MODEL,
    temperature=0.1,
    num_ctx=1024,
    keep_alive=0,
    client_kwargs={"timeout": 45.0}
)
ocr_engine = RapidOCR()
web_search_tool = DuckDuckGoSearchRun()


def _check_internet(timeout: float = 1.5) -> bool:
    try:
        socket.create_connection(("8.8.8.8", 53), timeout=timeout).close()
        return True
    except OSError:
        return False

def _fetch_textbook_excerpt(subject: str, chapter: str, question_text: str) -> dict:
    """Retrieves the top matching passage strictly from the subject's textbook (e.g., 'Science Textbook')."""
    try:
        vectorstore = get_vectorstore()
        target_label = f"{subject.strip()} Textbook".lower()

        # Fetch top 6 candidates and filter strictly to documents labeled '<Subject> Textbook'
        raw_docs = vectorstore.similarity_search(question_text, k=6)
        matched_docs = [
            d for d in raw_docs
            if target_label in d.metadata.get("labels", "").lower()
        ]

        # Fallback: match any document containing the subject name if no '<Subject> Textbook' label was used
        if not matched_docs:
            matched_docs = [
                d for d in raw_docs
                if subject.strip().lower() in d.metadata.get("labels", "").lower()
            ]

        if not matched_docs:
            return {
                "found": False,
                "text": f"No matching passage found in '{subject} Textbook'.",
                "source": "",
                "labels": ""
            }

        doc = matched_docs[0]
        fname = doc.metadata.get("source_file", "Textbook")
        page = doc.metadata.get("page_num", "?")
        lbls = doc.metadata.get("labels", "")
        return {
            "found": True,
            "text": doc.page_content.strip(),
            "source": f"{fname} (Page {page})",
            "labels": lbls
        }
    except Exception as e:
        return {"found": False, "text": f"Textbook lookup error: {e}", "source": "", "labels": ""}


def _fetch_web_summary(subject: str, question_text: str, correct_answer: str) -> dict:
    """Checks online status, searches DuckDuckGo, and summarizes into 30-40 words."""
    if not _check_internet():
        return {"online": False, "summary": "Offline mode: Connect to the internet for extra web insights."}
    try:
        query = f"Class 8 {subject} {question_text} {correct_answer}"
        raw_web = web_search_tool.invoke(query)
        prompt = (
            f"Summarize the key scientific/academic fact from these web results in strictly 30 to 40 words "
            f"for a Class 8 student:\nQuestion: {question_text} (Answer: {correct_answer})\nWeb Info: {raw_web[:1200]}"
        )
        summary = main_llm.invoke(prompt).content.strip()
        return {"online": True, "summary": summary}
    except Exception as e:
        return {"online": True, "summary": f"Web search unavailable: {e}"}

async def get_mcq_more_info_parallel(subject: str, chapter: str, question_text: str, correct_answer: str) -> dict:
    """Runs textbook RAG lookup and 30-40 word web summary in parallel."""
    t0 = time.perf_counter()
    logger.info(f"▶ START: Parallel MCQ More Info | Subject: {subject} | Chapter: {chapter}")

    textbook_task = asyncio.to_thread(_fetch_textbook_excerpt, subject, chapter, question_text)
    web_task = asyncio.to_thread(_fetch_web_summary, subject, question_text, correct_answer)

    textbook_res, web_res = await asyncio.gather(textbook_task, web_task)
    elapsed = round(time.perf_counter() - t0, 2)
    logger.info(f"✔ DONE : Parallel MCQ More Info ({elapsed}s)")

    return {
        "textbook": textbook_res,
        "web": web_res,
        "elapsed_sec": elapsed
    }
async def stream_mcq_more_info(subject: str, chapter: str, question_text: str, correct_answer: str):
    """Races textbook retrieval and web search, streaming each result to the UI as soon as ready."""
    t0 = time.perf_counter()
    logger.info(f"▶ START: Streaming MCQ More Info | Subject: {subject} | Chapter: {chapter}")

    def sse(payload: dict) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    def _web_search_only() -> dict:
        if not _check_internet():
            return {"online": False, "raw": ""}
        try:
            query = f"Class 8 {subject} {question_text} {correct_answer}"
            return {"online": True, "raw": web_search_tool.invoke(query)}
        except Exception as e:
            return {"online": True, "error": str(e)}

    # Launch both tasks simultaneously
    tb_task = asyncio.create_task(asyncio.to_thread(_fetch_textbook_excerpt, subject, chapter, question_text))
    tb_task.set_name("textbook")

    web_task = asyncio.create_task(asyncio.to_thread(_web_search_only))
    web_task.set_name("web")

    web_raw_data = None

    # Yield whichever finishes first (Textbook usually finishes in <0.1s!)
    for finished in asyncio.as_completed([tb_task, web_task]):
        res = await finished
        if "found" in res:
            logger.info(f"   ├─ Textbook excerpt ready ({time.perf_counter() - t0:.2f}s)")
            yield sse({"type": "textbook", "data": res, "elapsed": round(time.perf_counter() - t0, 2)})
        else:
            logger.info(f"   ├─ Web search results ready ({time.perf_counter() - t0:.2f}s)")
            web_raw_data = res

    # Stream the 30-40 word web summary token-by-token
    if not web_raw_data or not web_raw_data.get("online"):
        yield sse({"type": "web_token", "text": "Offline mode: Connect to the internet for extra web insights."})
    elif web_raw_data.get("error"):
        yield sse({"type": "web_token", "text": f"Web search unavailable: {web_raw_data['error']}"})
    else:
        yield sse({"type": "web_status", "message": "✍️ Summarizing web insight..."})
        prompt = (
            f"Summarize the key scientific/academic fact from these web results in strictly 30 to 40 words "
            f"for a Class 8 student:\nQuestion: {question_text} (Answer: {correct_answer})\nWeb Info: {web_raw_data['raw'][:1200]}"
        )
        for chunk in main_llm.stream(prompt):
            if chunk.content:
                yield sse({"type": "web_token", "text": chunk.content})

    total = round(time.perf_counter() - t0, 2)
    logger.info(f"✔ DONE : Streaming MCQ More Info ({total}s)")
    yield sse({"type": "done", "elapsed_sec": total})


VISUAL_KEYWORDS = ("draw", "plot", "graph", "diagram", "label", "chart", "sketch", "figure")

def encode_resized_image_base64(image_path: str, max_size: int = 512) -> str:
    t_res = time.perf_counter()
    logger.info(f"   ├─ [1B] Opening & resizing image: {image_path}")
    with Image.open(image_path) as img:
        orig_size = img.size
        img = img.convert("RGB")
        img.thumbnail((max_size, max_size))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
    logger.info(f"   ├─ [1B] Resized {orig_size} -> {img.size} ({len(b64_str)//1024} KB) in {time.perf_counter() - t_res:.2f}s")
    return b64_str

def analyze_uploaded_image(image_path: str, user_question: str) -> str:
    # Step A: RapidOCR
    t_ocr = time.perf_counter()
    logger.info("   ├─ [1A] Running RapidOCR on CPU...")
    ocr_text = ""
    try:
        result, _ = ocr_engine(image_path)
        if result:
            ocr_text = " ".join([line[1] for line in result]).strip()
        logger.info(f"   ├─ [1A] RapidOCR done ({time.perf_counter() - t_ocr:.2f}s) | Words found: {len(ocr_text.split())} | Text: '{ocr_text[:80]}'")
    except Exception as e:
        logger.error(f"   ├─ [1A] RapidOCR failed: {e}")

    needs_visual_desc = any(w in user_question.lower() for w in ("diagram", "label", "picture", "figure", "what is this", "identify"))

    if len(ocr_text.split()) >= 5 and not needs_visual_desc:
        logger.info("   └─ Using RapidOCR text directly (Skipping Vision LLM).")
        return f"Text from image: {ocr_text}"
    
    # If RapidOCR extracted 10+ words, we already have the diagram's text labels!
    if len(ocr_text.split()) >= 10:
        logger.info("   └─ RapidOCR extracted sufficient text (>=10 words); skipping Vision LLM.")
        return f"Extracted diagram/image text: {ocr_text}"


    # Step B: Resize Image
    b64_img = encode_resized_image_base64(image_path, max_size=512)

    # Step C: Call Ollama Vision LLM
    t_vlm = time.perf_counter()
    logger.info(f"   ├─ [1C] Sending image to Ollama ({VISION_MODEL}) - waiting for model load & inference...")
    try:
        msg = HumanMessage(content=[
            {"type": "text", "text": "Briefly describe this diagram, identify its key parts, or transcribe any math/text shown."},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}}
        ])
        vlm_desc = vision_llm.invoke([msg]).content.strip()
        logger.info(f"   └─ [1C] Ollama ({VISION_MODEL}) responded in {time.perf_counter() - t_vlm:.2f}s!")
    except Exception as e:
        logger.error(f"   └─ [1C] Ollama ({VISION_MODEL}) failed/timed out after {time.perf_counter() - t_vlm:.2f}s: {e}")
        return f"OCR Text: {ocr_text}" if ocr_text else "Could not analyze image due to vision model timeout."

    if ocr_text:
        return f"OCR Text: {ocr_text} | Visual Description: {vlm_desc}"
    return vlm_desc
async def stream_tutor_pipeline(
    subject: str = "General",
    raw_question: str = "",
    allow_web: bool = True,
    force_web: bool = False,
    short_answer: bool = False,
    image_path: Optional[str] = None,
    force_diagram: bool = False
):
    req_start = time.perf_counter()
    sources = []
    referred_books = []

    def sse(payload: dict) -> str:
        return f"data: {json.dumps(payload)}\n\n"

    try:
        # 1. Fast Multimodal Vision Analysis
        vision_context = ""
        if image_path and os.path.exists(image_path):
            t0 = time.perf_counter()
            yield sse({"type": "status", "message": "👁️ Reading uploaded image..."})
            vision_context = analyze_uploaded_image(image_path, raw_question)
            yield sse({"type": "vision", "vision_extracted": vision_context})
            await asyncio.sleep(0)

        # 2. Fast Query Rewriting (Skip LLM call in Short mode for instant retrieval!)
        if short_answer:
            optimized_query = (raw_question + " " + vision_context).strip()
            logger.info(f"⚡ FAST : Skipped LLM Query Rewrite in Short mode -> '{optimized_query[:60]}'")
            yield sse({"type": "query", "rewritten_query": optimized_query})
        else:
            t1 = time.perf_counter()
            logger.info("▶ START: Node 2 - Query Rewrite")
            yield sse({"type": "status", "message": "🔍 Optimizing search query..."})
            combined_input = raw_question + (f"\n[Image: {vision_context}]" if vision_context else "")
            rewrite_prompt = (
                f"Convert this Class 8 question into a 3-to-6 word textbook search query. "
                f"Output ONLY the keywords:\n{combined_input}"
            )
            optimized_query = fast_llm.invoke(rewrite_prompt).content.strip().strip('"')
            logger.info(f"✔ DONE : Query Rewrite -> '{optimized_query}' ({time.perf_counter() - t1:.2f}s)")
            yield sse({"type": "query", "rewritten_query": optimized_query})


        # 3. ChromaDB Retrieval (Skip if user clicked 'Search on Web' follow-up)
        retrieved_context = ""
        best_score = 999.0

        if not force_web:
            yield sse({"type": "status", "message": "📖 Searching indexed books..."})
            vectorstore = get_vectorstore()
            results_with_scores = vectorstore.similarity_search_with_score(optimized_query, k=3)

            if results_with_scores:
                best_score = results_with_scores[0][1]
                blocks = []
                for doc, score in results_with_scores:
                    fname = doc.metadata.get("source_file", "Textbook")
                    page = doc.metadata.get("page_num", "?")
                    lbls = doc.metadata.get("labels", "")
                    label_prefix = f"[{lbls}] " if lbls and lbls != "Unlabeled" else ""
                    tag = f"{label_prefix}{fname} (Page {page})"
                    sources.append(tag)
                    referred_books.append(f"{fname} ({lbls})" if lbls else fname)
                    blocks.append(f"[Source: {tag}]\n{doc.page_content}")
                retrieved_context = "\n\n---\n\n".join(blocks)
                sources = list(dict.fromkeys(sources))
                referred_books = list(dict.fromkeys(referred_books))

        # 4. Route Decision
        needs_web = force_web or (not retrieved_context.strip()) or (best_score > 0.90)

        # 5. Conditional Web Search
        if needs_web:
            if not allow_web and not force_web:
                msg = "I could not find this in your indexed books, and **Web Search** is turned off."
                yield sse({"type": "token", "text": msg})
                yield sse({
                    "type": "done",
                    "sources": [],
                    "referred_books": [],
                    "used_web": False,
                    "original_question": raw_question,
                    "total_time_sec": round(time.perf_counter() - req_start, 2)
                })
                return

            yield sse({"type": "status", "message": "🌐 Searching the web..."})
            try:
                retrieved_context = web_search_tool.invoke(f"Class 8 {optimized_query}")
                sources = ["DuckDuckGo Web Search"]
                referred_books = ["Web Search (DuckDuckGo)"]
            except Exception as e:
                retrieved_context = f"Web search error: {e}"
                sources = ["Web Search Error"]

        # 6. Token-by-Token Answer Streaming (With Optional 30-Word Cap)
        yield sse({"type": "status", "message": "✍️ Writing answer..."})
        vision_note = f"\nImage Content: {vision_context}" if vision_context else ""

        if short_answer:
            answer_prompt = (
                f"Answer in ONE short paragraph of 25 to 30 words maximum. Do not use bullet points or lists.\n"
                f"Question: {raw_question}{vision_note}\nContext:\n{retrieved_context[:1000]}"
            )
            # 45 tokens is roughly 30-33 words, forcing Ollama to stop generating early
            active_llm = short_llm
        else:
            answer_prompt = (
                f"You are a helpful Class 8 tutor. Explain clearly step-by-step suitable for a Class 8 student. "
                f"Base your answer strictly on the provided context.\n\n"
                f"Question: {raw_question}{vision_note}\n\nContext:\n{retrieved_context}"
            )
            active_llm = main_llm

        word_count = 0
        for chunk in active_llm.stream(answer_prompt):
             if chunk.content:
                yield sse({"type": "token", "text": chunk.content})
                if short_answer:
                    word_count += len(chunk.content.split())
                    if word_count >= 35:
                        break

        # 7. Keyword / Checkbox-Gated Visual Generation
        wants_visual = force_diagram or any(k in raw_question.lower() for k in VISUAL_KEYWORDS)
        if wants_visual:
            yield sse({"type": "status", "message": "📊 Drawing diagram..."})
            try:
                vis_prompt = (
                    f"Write ONLY Python matplotlib or PIL code (no explanations) to draw the requested diagram or label the image.\n"
                    f"Question: {raw_question}\nVision Context: {vision_context or 'None'}\n"
                    f"Uploaded Image Path: {image_path or 'None'}\n"
                    f"Save the output image to `OUTPUT_PATH`. Do not call plt.show()."
                )
                raw_code = main_llm.invoke(vis_prompt).content.strip()
                match = re.search(r"```python\s*(.*?)```", raw_code, flags=re.DOTALL)
                code = match.group(1) if match else raw_code

                fname = f"visual_{uuid.uuid4().hex[:8]}.png"
                out_path = os.path.abspath(os.path.join(IMAGE_OUTPUT_DIR, fname)).replace("\\", "/")
                code = code.replace("OUTPUT_PATH", f"'{out_path}'")
                exec(code, {"__builtins__": __builtins__})

                if os.path.exists(out_path):
                    yield sse({"type": "image", "image_url": f"http://localhost:8000/images/{fname}"})
            except Exception as e:
                logger.warning(f"   └─ Visual generation skipped: {e}")

        total_time = round(time.perf_counter() - req_start, 2)
        yield sse({
            "type": "done",
            "sources": sources,
            "referred_books": referred_books,
            "used_web": needs_web,
            "original_question": raw_question,
            "total_time_sec": total_time
        })

    except GeneratorExit:
        return
    except Exception as e:
        logger.exception(f"✖ CRITICAL ERROR inside stream_tutor_pipeline: {e}")
        yield sse({"type": "token", "text": f"\n\n**Backend Error:** {str(e)}"})
        yield sse({"type": "done", "sources": [], "referred_books": [], "used_web": False, "original_question": raw_question, "total_time_sec": round(time.perf_counter() - req_start, 2)})
