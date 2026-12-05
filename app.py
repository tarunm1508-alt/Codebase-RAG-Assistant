import ast
import io
import zipfile
from pathlib import PurePosixPath

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Codebase RAG Assistant", page_icon="🔎", layout="wide")
MAX_ARCHIVE_BYTES = 25 * 1024 * 1024
MAX_FILES = 500
MAX_FILE_BYTES = 1 * 1024 * 1024
ALLOWED = {".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs", ".cpp", ".c", ".h", ".cs", ".php", ".rb", ".md", ".json", ".yaml", ".yml"}
IGNORED = {"node_modules", ".git", "dist", "build", ".venv", "venv", "__pycache__", "vendor"}

def safe_name(name):
    path = PurePosixPath(name.replace("\\", "/"))
    return not path.is_absolute() and ".." not in path.parts and not any(part in IGNORED for part in path.parts)

def python_chunks(path, source):
    try:
        tree = ast.parse(source)
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        chunks = []
        lines = source.splitlines()
        for node in nodes:
            start = max(1, getattr(node, "lineno", 1))
            end = getattr(node, "end_lineno", start)
            snippet = "\n".join(lines[start - 1:end])
            label = getattr(node, "name", "code block")
            chunks.append({"path": path, "start": start, "end": end, "text": snippet, "label": label})
        if chunks:
            return chunks
    except SyntaxError:
        pass
    return line_chunks(path, source)

def line_chunks(path, source, window=70, overlap=12):
    lines = source.splitlines()
    result = []
    step = max(1, window - overlap)
    for offset in range(0, len(lines), step):
        part = lines[offset:offset + window]
        if not part:
            continue
        result.append({"path": path, "start": offset + 1, "end": offset + len(part), "text": "\n".join(part), "label": "lines"})
    return result

def read_archive(upload):
    if upload.size > MAX_ARCHIVE_BYTES:
        raise ValueError("ZIP is larger than the 25 MB limit.")
    chunks = []
    accepted_files = 0
    with zipfile.ZipFile(io.BytesIO(upload.getvalue())) as archive:
        for info in archive.infolist():
            if accepted_files >= MAX_FILES:
                break
            if info.is_dir() or info.file_size > MAX_FILE_BYTES or not safe_name(info.filename):
                continue
            suffix = PurePosixPath(info.filename).suffix.lower()
            if suffix not in ALLOWED:
                continue
            try:
                content = archive.read(info).decode("utf-8", errors="ignore")
            except Exception:
                continue
            if not content.strip():
                continue
            accepted_files += 1
            if suffix == ".py":
                chunks.extend(python_chunks(info.filename, content))
            else:
                chunks.extend(line_chunks(info.filename, content))
    return chunks

st.title("🔎 Codebase RAG Assistant")
st.caption("Upload a source ZIP, ask a question, and inspect the most relevant code snippets.")
st.warning("Uploaded code is treated as untrusted text. It is never executed. Do not upload secrets or code you cannot share.")

archive = st.file_uploader("Upload repository ZIP", type=["zip"])
question = st.text_input("Ask a question", placeholder="Where is authentication handled?")
if st.button("Search codebase", type="primary", disabled=not (archive and question.strip())):
    try:
        chunks = read_archive(archive)
        if not chunks:
            st.error("No supported source files were found in this ZIP.")
            st.stop()
        docs = [c["path"] + " " + c["label"] + "\n" + c["text"] for c in chunks]
        try:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=50000)
            matrix = vectorizer.fit_transform(docs)
        except ValueError:
            st.error("The uploaded files did not contain enough searchable words to build an index.")
            st.stop()
        query_vec = vectorizer.transform([question])
        scores = cosine_similarity(query_vec, matrix).ravel()
        if not scores.any():
            st.warning("No lexical overlap was found. Try using names of files, functions, classes, or technologies from the repository.")
            st.stop()
        ranked = scores.argsort()[::-1][:5]
        st.success(f"Indexed {len(chunks)} code chunks. Showing up to five relevant results.")
        for rank, idx in enumerate(ranked, 1):
            item = chunks[int(idx)]
            st.markdown(f"**{rank}. {item['path']} · lines {item['start']}-{item['end']} · relevance {scores[idx]:.3f}**")
            st.code(item["text"], language="python" if item["path"].endswith(".py") else "text")
        st.info("These are retrieval results, not a generated explanation. Read the cited code before drawing conclusions.")
    except zipfile.BadZipFile:
        st.error("That file is not a valid ZIP archive.")
    except Exception as exc:
        st.error(f"Could not index this repository: {exc}")
