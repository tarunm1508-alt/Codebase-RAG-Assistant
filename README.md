# Codebase RAG Assistant

A repository Q&A MVP that indexes source files from an uploaded ZIP archive and retrieves relevant code snippets for a question.

## Features
- Upload a ZIP of a source-code repository.
- Ignore common generated folders and binary files.
- Split Python files around top-level classes/functions where possible; use line-based chunks for other languages.
- Retrieve relevant snippets with TF-IDF and show file/line citations.
- Keep the retrieval process inspectable instead of inventing unsupported answers.

## Tech stack
Python, Streamlit, scikit-learn.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Current scope and limitations
This version is retrieval-only: it finds and displays relevant code, but does not use an LLM to compose natural-language answers. Python files receive AST-aware chunking; other languages use line windows. The app reads the ZIP in memory and does not execute repository code. Large archives are limited for responsiveness.

## Roadmap
- Add call-graph and import-graph context.
- Add semantic embeddings and a vector index.
- Add optional LLM-generated answers grounded in retrieved snippets.
- Evaluate AST-aware retrieval against naive text chunking on a fixed question set.

## Security
Repository code is treated as untrusted data. This app never runs uploaded code. Do not upload secrets, credentials, private keys, or source code you are not authorized to share.
