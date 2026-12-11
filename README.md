# Company Policy Q&A Assistant (RAG with Citations)

A Retrieval-Augmented Generation (RAG) REST API built with FastAPI, `sentence-transformers`, and the Google Gemini API. It answers employee policy questions strictly from Kestrel Nova Ltd's Markdown policy documents, returns verifiable section-level verbatim citations, and refuses questions outside the policy corpus.

---

## 1. Setup & Running the Service

### Prerequisites
- Python 3.10+
- A Google Gemini API key

### Installation
```bash
py -m venv .venv
# Windows (Git Bash):
source .venv/Scripts/activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Configuration
Copy `.env.example` to `.env` and add your Gemini API key:
```bash
cp .env.example .env
```

Edit `.env`:
```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
PORT=8000
```

### Start the API Server
```bash
python app.py
```
The service listens on `http://localhost:8000` by default (configurable via `PORT`).

### Verify Endpoints
```bash
curl -s http://localhost:8000/health

curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How much paternity leave do I get?"}'
```

### Run Evaluation
With `app.py` running in one terminal, run the evaluation script in a second terminal:
```bash
python evaluate.py
```
This runs all 15 questions in `test_questions.csv` against `POST /ask` and writes `results.csv`.

---

## 2. Models Used
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense embeddings, executed locally in memory with L2-normalized vectors for cosine similarity).
- **Generation Model:** `gemini-3.5-flash-lite` via `google-genai` using Structured Outputs (`response_schema`) to guarantee valid JSON matching `API_CONTRACT.md`.

---

## 3. Design Choices & Rationale

1. **Markdown Section-Aware Chunking (`rag.py`):**
   - Rather than fixed-character sliding windows—which can split rules mid-sentence or lose section numbers—each `.md` policy file is split by top-level numbered headings (`^##\s+(\d+)\.\s+(.*)$`).
   - Every chunk preserves exact metadata (`doc_id`, `section`, `title`, and verbatim body text), ensuring reliable `doc_id` and `section` citations.

2. **In-Memory Vector Retrieval (`top_k = 7`):**
   - Across the 10 policy files (~55 sections total), an in-memory NumPy cosine-similarity index over normalized `all-MiniLM-L6-v2` embeddings requires zero external database setup and runs in milliseconds.
   - Retrieving `top_k = 7` excerpts provides sufficient context to answer cross-document questions (such as combining `07_learning_and_development_policy` and `01_annual_leave_policy` in Q12).

3. **Two-Layer Refusal & Verbatim Quote Verification:**
   - **Pre-LLM Similarity Gate:** Questions whose highest cosine similarity score falls below `0.22` are immediately refused (`answered: false`, `citations: []`) without calling the LLM.
   - **Prompt Grounding & Substring Verification:** The LLM is instructed to rely solely on retrieved excerpts and refuse if any part of a question is unsupported. Returned quotes are normalized (stripping Markdown formatting and collapsing whitespace) and verified against the source policy file; any unverified citation is discarded, and if zero verified citations remain, the system safely falls back to a refusal.

---

## 4. Evaluation Summary (15 Test Questions)

- **Correct answers (`correct`):** 11 (Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q8, Q9, Q10, Q12)
- **Correct refusals (`correct_refusal`):** 3 (Q13, Q14, Q15)
- **Failures (`wrong_refusal`):** 1 (Q11 — refused a multi-part travel/expense approval question covered across `04_business_travel_policy#4` and `05_expense_reimbursement_policy#3`)
- **Missed refusals (`missed_refusal`):** 0

See `results.csv` for full answers, citations, outcomes, and failure notes.