import os
import re
import glob
import json
import random
from typing import List, Dict

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MCQ_DIR = os.path.join(BASE_DIR, "data", "mcqs")
os.makedirs(MCQ_DIR, exist_ok=True)

def list_available_chapters() -> List[Dict]:
    """Scans data/mcqs/*.json, extracts chapter numbers, and sorts numerically."""
    catalog = []
    for path in glob.glob(os.path.join(MCQ_DIR, "*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            file_id = os.path.splitext(os.path.basename(path))[0]
            match = re.search(r"ch0*(\d+)", file_id, re.IGNORECASE)
            ch_num = data.get("Chapter_num") or (int(match.group(1)) if match else 9999)
            chapter_label = f"Chapter {ch_num}" if ch_num != 9999 else file_id

            catalog.append({
                "file_id": file_id,
                "class": data.get("Class", 8),
                "subject": data.get("Subject", "General"),
                "chapter_num": int(ch_num),
                "chapter_label": chapter_label,
                "chapter_name": data.get("Chapter_name", "Unknown Chapter"),
                "total_questions": len(data.get("QuestionsMCQ", []))
            })
        except Exception as e:
            print(f"[MCQ Loader Warning] Could not read {path}: {e}")

    # Sort by Subject alphabetically, then by Chapter Number numerically (1, 2, ..., 10, 19)
    catalog.sort(key=lambda item: (item["subject"].lower(), item["chapter_num"]))
    return catalog


def build_quiz(file_ids: List[str], num_questions: int = 10, shuffle: bool = True) -> List[Dict]:
    """Pulls and mixes questions from one or multiple selected chapter JSON files."""
    pool = []
    for fid in file_ids:
        safe_name = os.path.basename(fid) + ".json"
        path = os.path.join(MCQ_DIR, safe_name)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        chapter_title = data.get("Chapter_name", fid)
        subject = data.get("Subject", "")
        for q in data.get("QuestionsMCQ", []):
            q_copy = dict(q)
            q_copy["source_chapter"] = chapter_title
            q_copy["subject"] = subject
            pool.append(q_copy)

    if shuffle:
        random.shuffle(pool)

    return pool[:min(num_questions, len(pool))]

def calculate_badge(score: int, total: int) -> Dict:
    """Assigns a badge and encouraging title based on student accuracy."""
    if total == 0:
        return {"badge": "🎯 Participant", "percent": 0, "message": "Quiz completed!"}
    pct = round((score / total) * 100)
    if pct == 100:
        return {"badge": "🏆 Grandmaster Scholar", "percent": pct, "message": "Flawless 100%! You mastered every concept."}
    elif pct >= 80:
        return {"badge": "🥇 Science Whiz (Gold)", "percent": pct, "message": "Outstanding work! Strong command over the chapter."}
    elif pct >= 60:
        return {"badge": "🥈 Rising Explorer (Silver)", "percent": pct, "message": "Good job! Review the explanations for missed questions."}
    else:
        return {"badge": "🌱 Curious Learner (Bronze)", "percent": pct, "message": "Keep practicing! Try Option 2 to revise the textbook chapter."}
