# AI Learning Service

`ai-learning-service` is a FastAPI-based backend service powering an AI learning and community platform. It combines local/remote LLM inference (**Qwen3.5 4B** via **Ollama**), document extraction (**Docling**), semantic retrieval (**Qdrant**), and strict schema validation (**Pydantic**) to deliver fast, grounded learning workflows without over-engineering.

Not every feature uses full RAG: semantic retrieval is reserved for features that genuinely need grounded lookup or similarity search (such as **AI Tutor** and **Duplicate Questions**), while structured features operate directly on selected lecture content, user performance data, or classification rules.

---

## Tech Stack

* **Language:** Python
* **API Framework:** FastAPI
* **Model Runtime:** Ollama
* **LLM:** Qwen3.5 4B (`qwen3.5:4b`)
* **Document Extraction:** Docling
* **Embeddings:** Multilingual embeddings (`multilingual-e5-small` / Qwen embeddings)
* **Vector Database:** Qdrant
* **Application Database:** PostgreSQL (owned primarily by the main backend/service layer, passing structured inputs as needed)
* **Validation & Schemas:** Pydantic
* **Background Jobs:** FastAPI background tasks initially; Redis + RQ when needed
* **Agent Orchestration:** Direct workflow modules initially; LangGraph later if needed

---

## Supported Features

1. **Lecture Summary:** `Extract -> Summarize -> Validate`
2. **Mind Map:** `Extract -> Analyze -> Build Graph`
3. **AI Tutor:** `Retrieve -> Generate -> Cite`
4. **Quiz Generator:** `Retrieve/Select Content -> Generate Questions`
5. **Flashcards:** `Extract Concepts -> Generate Cards`
6. **Performance Analysis:** `Analyze Quiz Results -> Identify Weak Topics`
7. **Personalized Plan:** `Analyze Progress -> Generate Plan`
8. **Community Moderation:** `Classify -> Flag -> Human Review`
9. **Duplicate Questions:** `Embed -> Similarity Search`

---
## Local Setup & Running the Project

Follow these steps to set up and run `ai-learning-service` locally on your machine:

### Prerequisites
* **Python 3.10+** installed
* **Ollama** installed and running locally ([ollama.com](https://ollama.com))

### Step 1: Clone & Create a Virtual Environment
```bash
git clone <your-repo-url>
cd ai-learning-service
python -m venv .venv
```
Activate the virtual environment:
* **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
* **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Pull Required Ollama Models
Download the chat model and the embedding model before starting the API:
```bash
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
```

### Step 4: Configure Environment Variables
Copy `.env.example` to `.env` and adjust values if needed:
* **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.example .env
  ```
* **Linux / macOS:**
  ```bash
  cp .env.example .env
  ```

### Step 5: Run the FastAPI Server
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Once running, open the interactive API docs at `http://localhost:8000/docs`.

### Available Study Endpoints

* `POST /documents` — Upload a PDF, DOCX, PPTX, TXT, MD, or HTML file as multipart form data with `course_id` and `file`; `document_id` is optional.
* `POST /summaries` — Generate a summary from indexed course material. The JSON body requires `course_id`; `document_id` and `topic` are optional.
* `POST /quizzes` — Generate questions from indexed course material. The JSON body requires `course_id`; it supports optional `document_id` and `topic`, plus `num_questions`, `difficulty`, and `question_type`.

Uploaded documents are chunked, embedded, and stored in Qdrant for the summary and quiz endpoints.

### Performance analysis

Call `POST /analytics/performance` from the course backend with 1–20 questions from
one attempt. Use the original questions and answer key from `/quizzes`, adding
`topic` and `student_answer` to each. The service trusts the submitted key.
Use the exact option text or JSON `null` for a skipped question.

```json
{
  "course_id": "cs101",
  "target_language": "ar",
  "quiz_results": [
    {
      "topic": "Python",
      "question": "Which keyword defines a function?",
      "question_type": "multiple_choice",
      "options": ["def", "for", "if", "while"],
      "correct_answer": "def",
      "student_answer": "for",
      "difficulty": "easy",
      "explanation": "def introduces a function definition."
    }
  ]
}
```

Python calculates accuracy as correct answers divided by all questions, including
skips. The report groups results by topic and difficulty. Attempt levels start at
0% (beginner), 50% (developing), 75% (proficient) and 90% (advanced).
Topics below 60% are listed in `metrics.weak_topics` weakest first. Topics from
60% to 79.99% appear in `metrics.needs_review_topics` weakest first. Strengths
start at 80% and are ordered strongest first. `explanation` is optional when
submitting student answers. Two or more wrong selections flag a topic for
repeated errors.
Topics with no answers appear in `unassessed_topics` instead of weak topics.
An entirely skipped attempt has level `insufficient_data` and a zero score.
These labels describe this attempt only, including topics sampled just once.

Optional `student_id` is echoed locally. Feedback defaults to Arabic (`ar` or
`Arabic`), with English available via `en` or `English`. Set `include_feedback`
to false for scores without Ollama. Check `feedback_status` for `generated`,
`not_requested`, `unavailable` or `invalid_output`. Metrics remain available
when the model is offline or its response fails validation.

### Community moderation

Call `POST /community/moderate` before publishing a question, answer, comment or post.
Only `submission_text` is required (1 to 8,000 characters). The default type is
`question`. The course backend can supply a topic, guidelines and a preferred
language for the model's explanation (`en`, `English`, `ar` or `Arabic`).

```json
{
  "submission_text": "Can I get a hint about Python loops?",
  "submission_type": "question",
  "course_topic": "Python",
  "community_guidelines": "Give hints and encourage independent work.",
  "target_language": "en"
}
```

Use `action` to decide what happens next. HTTP 200 alone does not mean approval.

| Action | What the calling service should do |
| --- | --- |
| `approve` | Allow publication. Requires no reported concerns and confidence of at least 0.80. |
| `reject` | Block a clear violation involving abuse, spam or cheating. Requires at least medium severity and confidence of 0.90 or higher. |
| `flag_for_review` | Hold publication and route the item to a moderator. Check `review_reason` for the cause. |

The service returns `categories`, `severity`, `confidence`, `reason`, `decision_source`,
`review_reason` and `requires_human_review` alongside the action. Confidence is
self-reported by the model. Missing scores are returned as `null`.
Possible contact details and repeated links can trigger review locally.
Privacy or safety concerns, uncertain decisions, input beyond the model's
context budget, timeouts, overload and invalid model output also require review.
The calling service stores submissions and manages the review queue.

Identical requests share one in-flight model call. Each worker reuses up to
256 validated decisions for two minutes, keyed by the full request including
context and language. Fallback responses are never cached.

### Duplicate questions detection

Use the community endpoints to index existing student questions and detect
semantically similar or paraphrased duplicates using embeddings and Qdrant
(`COMMUNITY_COLLECTION_NAME`, default threshold `DUPLICATE_SIMILARITY_THRESHOLD = 0.85`):

* `POST /community/questions` — Embed and upsert a community question (`course_id`, `question_id`, `question`, optional `body` and `topic`). Re-indexing the same `(course_id, question_id)` overwrites the existing point.
* `POST /community/duplicate-questions` — Return matching questions with `similarity_score` (`0.0–1.0`), `similarity_percent` (`0–100`), and `is_duplicate`. Supports optional `body`, `topic`, `exclude_question_id`, `top_k` (`1–20`, default `5`), and `similarity_threshold` (`0.0–1.0`). Returns `200 OK` with an empty list if the collection has not been created yet.
* `DELETE /community/questions/{question_id}?course_id=...` — Remove an indexed question from Qdrant. Returns `deleted: false` if the question is missing or belongs to another course.

Search uses the configured embedding model for both indexing and lookup. Invalid
vectors trigger one CPU retry. After a successful retry, community questions use
the CPU for five minutes before trying the default device again. Invalid vectors
are never written. Re-index any questions previously saved with zero vectors.

The similarity threshold is inclusive. Treat scores as similarity measures
without interpreting them as probabilities. The service expands common gradient
descent terms and filters several opposing operations, such as converting two
types in reverse order. The stored text is preserved. Present matches as
suggestions, especially for dialects, abbreviations and mixed-language questions.

### Additional AI Capabilities

* **YouTube & Audio Ingestion:** `POST /documents/youtube` extracts transcripts using `youtube-transcript-api` with automatic `yt-dlp` + `faster-whisper` fallback, chunks and stores them in Qdrant, and optionally summarizes the lecture.
* **Document Deletion:** `DELETE /documents/{document_id}?course_id=...` deletes one document's vectors; `DELETE /documents?course_id=...` deletes all vectors for a course.
* **Cross-Encoder Reranker & Global Summary in RAG:** `POST /tutor` supports `use_reranker` (powered by `RERANK_ENABLED` / `RERANK_MODEL`) and `include_summary` (injecting stored `course_summary` points excluded from normal chunk retrieval).
* **Live SSE Tutor Streaming:** `POST /tutor/stream` streams Server-Sent Events (`meta`, `token`, `done`, `error`).
* **Map-Reduce Summarization:** `POST /summaries` supports `use_map_reduce` for long courses and `save_course_summary` to persist the summary in Qdrant for tutor context injection.
* **Flashcards Deduplication & Leitner Spaced Repetition:** `POST /flashcards` accepts `existing_fronts` and `deduplicate` (returns `duplicates_removed`). `POST /flashcards/review` and `POST /flashcards/next-due` implement 5-box Leitner scheduling (`1, 2, 4, 7, 14` days).
* **Local Embedding Fallback:** Set `EMBEDDING_FALLBACK_MODEL` to fall back to `sentence-transformers` if Ollama embeddings are unavailable.
* **Background Jobs:** `POST /jobs/ingest/youtube`, `POST /jobs/summaries`, and `GET /jobs/{job_id}` track long-running ingestion and summarization tasks (with optional `CELERY_BROKER_URL` support).

Optional packages for these extras are listed in `requirements-optional.txt` (`pip install -r requirements-optional.txt`).

### Health, Docker & Live Verification

* `GET /health/details` — Reports live Ollama and Qdrant connectivity (`ok` or `degraded`). Protected by `SERVICE_API_KEY` when enabled.
* `docker compose up --build` — Starts `ollama`, `qdrant`, and `ai-service` together using `Dockerfile` and `docker-compose.yml`.
* `python -m app.evaluation.live_smoke` — Runs a real end-to-end smoke benchmark against live Ollama (`qwen3.5:4b` + `qwen3-embedding:0.6b`) using an isolated in-memory Qdrant instance, reporting per-step latency, validity rate, and citation grounding rate.

---


## Repository Structure

```text
ai-learning-service/
├── app/
│   ├── main.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── documents.py
│   │   ├── tutor.py
│   │   ├── summaries.py
│   │   ├── mindmaps.py
│   │   ├── quizzes.py
│   │   ├── flashcards.py
│   │   ├── analytics.py
│   │   └── community.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── model_manager.py
│   │   ├── prompt_manager.py
│   │   └── exceptions.py
│   ├── document_processing/
│   │   ├── __init__.py
│   │   ├── parser.py
│   │   ├── chunker.py
│   │   └── metadata.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── llm.py
│   │   └── embeddings.py
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── vector_store.py
│   │   ├── retriever.py
│   │   └── context_builder.py
│   ├── workflows/
│   │   ├── __init__.py
│   │   ├── ingestion.py
│   │   ├── tutor.py
│   │   ├── summary.py
│   │   ├── mindmap.py
│   │   ├── quiz.py
│   │   ├── flashcards.py
│   │   ├── performance.py
│   │   ├── learning_plan.py
│   │   ├── moderation.py
│   │   └── duplicate_questions.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── common.py
│   │   ├── document.py
│   │   ├── tutor.py
│   │   ├── summary.py
│   │   ├── mindmap.py
│   │   ├── quiz.py
│   │   ├── flashcards.py
│   │   ├── analytics.py
│   │   └── community.py
│   └── evaluation/
│       ├── datasets/
│       ├── metrics.py
│       └── benchmarks.py
├── tests/
│   ├── test_rag.py
│   ├── test_workflows.py
│   └── test_api.py
├── .env.example
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

### Root & Testing Files
* `requirements.txt` — Python package dependencies for the API, model runtime client, document parser, vector store, and validation.
* `.env.example` — Template of required environment variables (Ollama URL, model names, Qdrant path/URL, chunking/retrieval settings).
* `Dockerfile` — Container definition for building and deploying `ai-learning-service`.
* `docker-compose.yml` — Multi-service local/production setup orchestrating `ai-learning-service`, Ollama, and Qdrant (as needed).
* `README.md` — Project overview, architecture guide, feature mapping, and repository reference.
* `tests/` — Automated unit and integration tests (`test_rag.py`, `test_workflows.py`, `test_api.py`).

### Entrypoint (`app/main.py`)
* `app/main.py` — Application entrypoint. Initializes the FastAPI instance, manages startup/shutdown lifecycles (models, vector store connections), registers API routers, and attaches exception handlers.

### `app/api/` — HTTP Layer
Thin route handlers responsible for receiving HTTP requests, validating payloads via `app/schemas/`, invoking `app/workflows/`, and returning responses (including streaming responses where applicable).

* `app/api/__init__.py` — Package initializer for API routers.
* `app/api/documents.py` — Endpoint for uploading study materials into the course collection.
* `app/api/tutor.py` — Conversational endpoint for the **AI Tutor** feature, supporting grounded Q&A and streaming output.
* `app/api/summaries.py` — Endpoint for generating **Lecture Summary** outputs.
* `app/api/mindmaps.py` — Endpoint for generating **Mind Map** graph structures.
* `app/api/quizzes.py` — Endpoints for **Quiz Generator** (and quiz evaluation/grading workflows if exposed here).
* `app/api/flashcards.py` — Endpoint for generating **Flashcards** from study material.
* `app/api/analytics.py` — Endpoints for **Performance Analysis** and **Personalized Plan** generation.
* `app/api/community.py` — Endpoints for **Community Moderation** and **Duplicate Questions** detection.

### `app/core/` — Core Configuration & Shared Services
Cross-cutting infrastructure used across the application.

* `app/core/__init__.py` — Package initializer for core utilities.
* `app/core/config.py` — Centralized configuration loaded from environment variables using Pydantic `BaseSettings`.
* `app/core/model_manager.py` — Manages initialization, caching, and access to LLM/embedding clients and shared infrastructure instances.
* `app/core/prompt_manager.py` — Stores and formats system/task prompts, grounding/anti-hallucination instructions, and output formatting rules.
* `app/core/exceptions.py` — Custom domain exceptions (e.g., parsing errors, empty retrieval, model errors) mapped to consistent HTTP responses.

### `app/document_processing/` — Document Ingestion & Preparation
Transforms raw uploaded files into clean, structured, metadata-enriched chunks ready for storage or direct feature generation.

* `app/document_processing/__init__.py` — Package initializer for document processing modules.
* `app/document_processing/parser.py` — Extracts text, sections, and tables from documents using **Docling**.
* `app/document_processing/chunker.py` — Splits parsed content into manageable chunks with controlled size and overlap.
* `app/document_processing/metadata.py` — Builds and normalizes metadata (document ID, course/lecture identifiers, page/section info, hashes) for filtering and citations.

### `app/models/` — Model Client Wrappers
Isolates direct communication with AI models so switching models or endpoints does not break workflows.

* `app/models/__init__.py` — Package initializer for model wrappers.
* `app/models/llm.py` — Wrapper around **Qwen3.5 4B** via **Ollama**, supporting standard generation, streaming, thinking mode control, and structured JSON output.
* `app/models/embeddings.py` — Wrapper for generating text embeddings used in semantic search and duplicate question matching.

### `app/rag/` — Retrieval & Context Assembly
Handles vector persistence, semantic search, and prompt context construction.

* `app/rag/__init__.py` — Package initializer for RAG components.
* `app/rag/vector_store.py` — **Qdrant** client wrapper managing collections (e.g., course materials and community questions), upserts, deletes, and similarity queries.
* `app/rag/retriever.py` — Queries `vector_store.py` using embedded queries and metadata filters to fetch relevant chunks or similar questions.
* `app/rag/context_builder.py` — Formats retrieved chunks with source references/citations and enforces context budget limits before passing prompts to the LLM.

### `app/workflows/` — Feature & Pipeline Orchestration
Contains the business logic for each capability, keeping `app/api/` thin and reusable across HTTP routes, background tasks, tests, and evaluation scripts.

* `app/workflows/__init__.py` — Package initializer for workflows.
* `app/workflows/ingestion.py` — End-to-end document pipeline: `Parse -> Chunk -> Embed -> Store in Qdrant`.
* `app/workflows/tutor.py` — **AI Tutor** workflow: `Retrieve -> Generate -> Cite`.
* `app/workflows/summary.py` — **Lecture Summary** workflow: `Extract -> Summarize -> Validate`.
* `app/workflows/mindmap.py` — **Mind Map** workflow: `Extract -> Analyze -> Build Graph`.
* `app/workflows/quiz.py` — **Quiz Generator** workflow: `Retrieve/Select Content -> Generate Questions`.
* `app/workflows/flashcards.py` — **Flashcards** workflow: `Extract Concepts -> Generate Cards`.
* `app/workflows/performance.py` — **Performance Analysis** workflow: `Analyze Quiz Results -> Identify Weak Topics`.
* `app/workflows/learning_plan.py` — **Personalized Plan** workflow: `Analyze Progress -> Generate Plan`.
* `app/workflows/moderation.py` — **Community Moderation** workflow: `Classify -> Flag -> Human Review`.
* `app/workflows/duplicate_questions.py` — **Duplicate Questions** workflow: `Embed -> Similarity Search`.

### `app/schemas/` — Pydantic Data Contracts
Defines strict request, response, and structured LLM output schemas to keep API contracts and JSON payloads predictable.

* `app/schemas/__init__.py` — Package initializer for schemas.
* `app/schemas/common.py` — Shared response wrappers, status models, and source citation schemas.
* `app/schemas/document.py` — Request/response models for document upload, processing status, and deletion.
* `app/schemas/tutor.py` — Request/response/message models for AI Tutor conversations.
* `app/schemas/summary.py` — Structured schema for lecture summaries.
* `app/schemas/mindmap.py` — Structured schema for mind map nodes and edges/relationships.
* `app/schemas/quiz.py` — Structured schema for generated quiz questions, choices, answers, and explanations.
* `app/schemas/flashcards.py` — Structured schema for study flashcards.
* `app/schemas/analytics.py` — Schemas for performance analysis reports and personalized study plans.
* `app/schemas/community.py` — Schemas for content moderation verdicts and similar/duplicate questions.

### `app/evaluation/` — Quality & Performance Benchmarking
Tools and datasets to test accuracy, grounding, JSON reliability, and latency before shipping changes.

* `app/evaluation/datasets/` — Test datasets (sample lecture Q&A pairs, edge cases, out-of-scope questions, community samples).
* `app/evaluation/metrics.py` — Evaluation metrics (retrieval relevance, grounding/faithfulness, schema validity, classification/similarity checks).
* `app/evaluation/benchmarks.py` — Scripts to run batch evaluations and measure latency/throughput across workflows.

---

## Data Flow Conventions

* **Grounded Q&A (`tutor.py`):** User query + optional filters -> `retriever.py` -> `context_builder.py` -> `prompt_manager.py` -> `llm.py` (`Qwen3.5 4B`) -> streamed/structured answer with citations.
* **Content-Driven Generation (`summary.py`, `mindmap.py`, `flashcards.py`, `quiz.py`):** Target lecture/topic content (selected directly or retrieved) -> `prompt_manager.py` -> `llm.py` with Pydantic schema (`app/schemas/`) -> validated JSON output.
* **Duplicate Question Detection (`duplicate_questions.py`):** New question -> `embeddings.py` -> similarity search in `Qdrant` -> return top matches above threshold.
* **Performance, Planning & Moderation (`performance.py`, `learning_plan.py`, `moderation.py`):** Structured metrics/progress or post/comment text -> `prompt_manager.py` -> `llm.py` with Pydantic schema -> validated result.
