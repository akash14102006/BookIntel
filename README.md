# BookIntel

AI-powered book summarization platform with upload/paste input, transformer-enabled summarization, concept mindmap extraction, role-based access, and multi-format exports.

## Features

- Upload PDF/TXT or paste raw text/abstract
- Preprocessing pipeline (cleaning, repeated-line removal, sentence segmentation)
- Token-based chunking with overlap for long content
- Real summarization service:
  - GPT API (if `OPENAI_API_KEY` is set)
  - Local transformer model fallback (BART/T5 via `transformers` if available)
  - Heuristic fallback if model provider is unavailable
- Multi-output summaries:
  - Short summary
  - Detailed summary
  - Bullet points
  - Concept mindmap data
- Async processing with progress status endpoint
- ROUGE evaluation and score logging (`instance/rouge_scores.jsonl`)
- Download summary reports as TXT / PDF / DOCX
- Authentication + admin dashboard and role controls

## Project Structure

- `app/routes/books.py` - upload, processing status, view, download
- `app/routes/auth.py` - login/register/google-firebase session endpoints
- `app/routes/admin.py` - admin dashboard and role management
- `app/utils.py` - extraction, preprocessing, summary orchestration
- `app/services/transformer_summarizer.py` - token chunking + transformer summarizer service
- `app/services/evaluation.py` - ROUGE computation and score logging

## Setup (Windows PowerShell)

```powershell
cd C:\Users\akash\Downloads\Internship\book_summarizer
& "C:\Users\akash\AppData\Local\Programs\Python\Python312\python.exe" -m uv pip install -r requirements.txt
& "C:\Users\akash\AppData\Local\Programs\Python\Python312\python.exe" run.py
```

App URL: `http://127.0.0.1:5000`

## Environment Variables

Create `.env` based on `.env.example` and set values:

- `SECRET_KEY`
- `FIREBASE_WEB_API_KEY`
- `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` (optional backend OAuth flow)
- `OPENAI_API_KEY` (enables GPT summarizer)
- `OPENAI_SUMMARY_MODEL` (optional, default `gpt-4o-mini`)
- `SUMMARIZER_PROVIDER` (`auto`, `gpt`, `local`, `bart`, `t5`)
- `HF_LOCAL_MODEL` (optional, default `sshleifer/distilbart-cnn-12-6`)

## Async Processing Flow

1. Upload accepted and book row created with `processing_status=queued`
2. Background thread starts processing
3. UI polls `/books/<id>/status`
4. On completion, status becomes `completed` and summaries appear

## Exports

`/books/<id>/download?format=txt`
`/books/<id>/download?format=pdf`
`/books/<id>/download?format=docx`

## Admin Controls

- First registered user is assigned `admin`
- Admin dashboard at `/admin/dashboard`
- Promote/demote users between `user` and `admin`

## Testing

```powershell
cd C:\Users\akash\Downloads\Internship\book_summarizer
& "C:\Users\akash\AppData\Local\Programs\Python\Python312\python.exe" -m pytest -q
```

## Deployment

### Option 1: Render/Railway (Gunicorn)

- Install dependencies from `requirements.txt`
- Start command: `gunicorn run:app`
- `Procfile` is included: `web: gunicorn run:app`

### Option 2: Streamlit/Heroku style adaptation

- Use `run:app` as WSGI entrypoint
- Ensure `.env` variables are configured on host

## Current Limitations

- ROUGE is computed against source text as proxy quality metric (no gold reference summaries)
- OCR for scanned/image-only PDFs is not yet integrated
- Background processing uses in-process threads (for larger scale, move to Celery/RQ)

## Next Suggested Improvements

1. Add OCR pipeline (`pytesseract` or cloud OCR) for scanned PDFs
2. Move async processing to task queue (Celery + Redis)
3. Add chapter-wise summaries and timeline extraction
4. Persist ROUGE scores in DB table for analytics
