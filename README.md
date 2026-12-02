# DocuChat

Upload documents (.txt, .md, .pdf) and ask questions about them. DocuChat finds the most relevant passages, sends them to an LLM, and shows the answer with the sources it used.

Built with **Python, FastAPI, the Anthropic API, and a plain HTML/JavaScript frontend**.

## How it works

1. **Ingest:** an uploaded file is converted to text (PDFs via `pypdf`) and split into overlapping ~800-character chunks.
2. **Retrieve:** a question is matched to chunks using TF-IDF cosine similarity, implemented in `app/store.py` with no external search library.
3. **Answer:** the top 4 chunks are sent to the model with an instruction to answer only from those excerpts and cite them. If the answer is not in the documents, the model says so.
4. **Show sources:** the UI lists the passages behind each answer so you can verify it.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=your-api-key     # Windows PowerShell: $env:ANTHROPIC_API_KEY="..."
uvicorn app.main:app --reload
```

Open http://localhost:8000, upload `samples/company_leave_policy.txt`, and ask "How many days of sick leave do I get?".

Without an API key the app still runs and returns the most relevant excerpts instead of a written answer. Set `DOCUCHAT_MODEL` to use a different model.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/documents` | Upload a file (multipart `file`) |
| GET | `/api/documents` | List uploaded documents |
| DELETE | `/api/documents/{id}` | Remove a document |
| POST | `/api/ask` | `{"question": "...", "doc_id": null}` returns the answer and sources |
| GET | `/api/health` | Health check |

Interactive docs are at `/docs`.

## Design notes

- File type and size are validated (5 MB limit); empty and corrupt files return clear errors.
- Document text is treated as untrusted data in the prompt, so instructions hidden inside a document are not followed. The frontend uses `textContent`, so model or document text is never rendered as HTML.
- LLM failures return a 502 with the reason instead of crashing.
- Documents are stored in memory and reset when the server restarts. A database or vector store (for example PostgreSQL with pgvector) is the natural next step.

## Tests

```bash
pytest
```

The tests cover chunking, retrieval ranking, upload/list/delete, validation, the no-key fallback, LLM error handling, and prompt construction, with the LLM call mocked.

## Project layout

```
app/main.py      FastAPI routes and validation
app/store.py     chunking and TF-IDF retrieval
app/llm.py       Anthropic API call and prompt
static/index.html  chat UI
tests/           pytest suite
```
