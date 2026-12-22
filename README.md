# 🎓 Class 8 Agentic AI Tutor (100% Local & Offline-Ready)

An interactive, zero-cost **Agentic RAG & Quiz Desktop Application** built for Class 8 students using **FastAPI**, **Ollama**, **ChromaDB**, and a self-contained **HTML/JavaScript** frontend. It runs completely locally on Windows 11 with no API fees or token limits—supporting textbook Q&A, photo/diagram analysis, programmatic PNG diagram generation, and chapter-wise MCQ quizzes with badges.

![App Overview Banner](code/docs/images/app-overview-placeholder.png)
![App Overview Banner](code/docs/images/app-overview-placeholder1.png)
---

## ✨ Key Features

### 1️⃣ Practice MCQs & Gamified Badges
* **Multi-Chapter Selection:** Filter by subject and select a single chapter (e.g., *Chapter 1*) or mix questions across multiple chapters (e.g., *Chapter 1 + Chapter 10*).
* **Instant Feedback & Explanations:** Highlights correct and incorrect options immediately and displays detailed reasoning.
* **Streaming "More Info" Race:** Clicking **🔍 More Info** runs two tasks concurrently—fetching the exact passage from the subject's textbook while streaming a 30–40 word web insight when online.
* **Final Score & Badges:** Automatically calculates percentage accuracy and awards achievement badges (*Grandmaster Scholar*, *Gold*, *Silver*, *Bronze*).

![MCQ Quiz & Badge Screenshot](code/docs/images/mcq-quiz-placeholder.png)
![MCQ Quiz & Badge Screenshot](code/docs/images/mcq-quiz-placeholder1.png)

### 2️⃣ Ask Textbook (Agentic RAG + Multimodal)
* **Drag-and-Drop Library Ingestion:** Upload **PDF books/papers** or **Image notes/diagrams** via two dedicated drag-and-drop tiles.
* **Custom Label Tagging:** Tag uploaded documents with preset labels (*Class 8*, *Science Textbook*, *Science Previous Paper*, *Geography Book*) or create custom labels on the fly.
* **Scrollable Indexed File Library:** Displays all indexed files alongside their applied label badges.
* **Adaptive Agentic Pipeline:**
  * **Vision & OCR (`RapidOCR` + `moondream`):** Extracts text and equations from uploaded student photos in seconds and falls back to a lightweight Vision LLM for unlabeled diagrams.
  * **Smart Retrieval (`ChromaDB` + `all-MiniLM-L6-v2`):** Searches indexed books locally on CPU without evicting the Ollama chat LLM from RAM.
  * **Conditional Web Search (`DuckDuckGo`):** Queries the web *only* when textbook context is missing and the **Web** toggle is enabled.
  * **Short Mode (~30 Words):** Checking **Short** skips query rewriting and enforces a ~30-word token cap for ultra-fast responses.
  * **Diagram & Photo Labeling (`Matplotlib` / `Pillow`):** Generates clean PNG charts, geometry figures, or labeled diagrams when requested.
  * **Transparent Citations & Next-Step Prompts:** Displays exact book/page sources and offers one-click follow-up actions (*Search on Web*, *Show in Bullet Points*, *Ask Another Query*).

![Ask Textbook & Diagram Screenshot](code/docs/images/ask-textbook-placeholder.png)
![Ask Textbook & Diagram Screenshot](code/docs/images/ask-textbook-placeholder1.png)
---

## 🛠️ Prerequisites

Before setting up the project, install these two tools on your Windows 11 machine:

1. **Python 3.11 or newer** — Download from [python.org](https://python.org) *(Make sure to check **"Add Python to PATH"** during installation)*.
2. **Ollama for Windows** — Download and install from [ollama.com](https://ollama.com).

---

## 📥 Step-by-Step Setup Guide

### 1. Clone the Repository
Open PowerShell or Command Prompt and clone the project:
```powershell
git clone https://github.com/AdhirGarg/school.git
cd school
```

### 2. Pull the Local AI Models via Ollama
Download the lightweight local language and vision models (one-time download):
```powershell
ollama pull qwen2.5:3b
ollama pull moondream
```
*(Optional Performance Tip: Add Windows Environment Variables `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KEEP_ALIVE=30m`, then restart Ollama from the Windows system tray for faster responses).*

### 3. Create a Virtual Environment & Install Dependencies
Inside the project root folder, run:
```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```
*(Note: If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once and re-run `.\venv\Scripts\activate`).*

---

## 🚀 How to Run the Application

### Step 1: Start the FastAPI Backend
* **Option A (Windows Batch Script):** Double-click **`start_backend.bat`** in the project root folder.
* **Option B (Terminal):**
  ```powershell
  .\venv\Scripts\activate
  uvicorn backend.main:app --reload --reload-dir backend
  ```
Wait until the terminal displays:
`Uvicorn running on http://127.0.0.1:8000` and `Application startup complete`.

### Step 2: Open the Frontend UI
1. Navigate to the `frontend/` folder in Windows File Explorer.
2. Double-click **`index.html`** to open it in Chrome, Edge, or any modern browser.
   *(Tip: Opening `index.html` directly in your browser avoids auto-reloads when uploading PDFs or generating diagrams).*

---

## 📖 Quick Usage Walkthrough

1. **Practice MCQs:**
   * Click **1️⃣ Practice MCQs** in the top bar.
   * Select one or more chapters (hold `Ctrl` to multi-select), pick the number of questions, and click **Start Quiz 🚀**.
   * After selecting an answer, click **🔍 More Info** to compare the textbook excerpt against a live web summary.
2. **Ask Textbook:**
   * Click **2️⃣ Ask Textbook** in the top bar.
   * Select or add **Labels** (e.g., `Class 8`, `Science Textbook`), then drag and drop a PDF or Image onto the upload tiles to index it.
   * Type your question in the bottom bar (check **Short** for fast ~30-word answers or **Diagram** for PNG plots) and click **Ask 🚀**.

---

## ➕ Adding New MCQ Chapters

To add more subjects or chapters, create a JSON file inside `data/mcqs/` named `<subject>_ch<number>.json` (for example, `science_ch2.json` or `maths_ch1.json`):

```json
{
  "Class": 8,
  "Subject": "Science",
  "Chapter_num": 1,
  "Chapter_name": "Living World and Classification of Microbes",
  "NumQuestions": 20,
  "QuestionsMCQ": [
    {
      "Num": 1,
      "Question_text": "Who proposed the Five Kingdom system of classification in 1969?",
      "Question_image": "",
      "Options": {
        "1": "Carl Linnaeus",
        "2": "Robert Harding Whittaker",
        "3": "Ernst Haeckel",
        "4": "Chatton"
      },
      "Correct Option": 2,
      "Reason_for Correct": "Option 2 is correct because Robert Harding Whittaker proposed the Five Kingdom classification in 1969."
    }
  ]
}
```
Refresh the browser page, and the new chapter will automatically appear in numerical order inside the quiz selector.

---

## 📂 Project Structure

```text
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI server, SSE streaming endpoints & static image hosting
│   ├── agent.py             # Agentic RAG pipeline, Vision/OCR, Short mode & PNG generator
│   ├── ingest.py            # PDF & Image ingestion, ChromaDB indexing & label registry
│   ├── mcq_service.py       # JSON MCQ loader, multi-chapter quiz mixer & badge calculator
│   └── logger.py            # Step-by-step execution timer & performance logger
├── frontend/
│   └── index.html           # Self-contained responsive UI (Zero external CDN dependencies)
├── data/
│   └── mcqs/                # Chapter MCQ JSON files (e.g., science_ch1.json)
├── docs/
│   └── images/              # Place README screenshots here
├── requirements.txt         # Python dependencies
├── start_backend.bat        # One-click Windows startup script
└── README.md
```
