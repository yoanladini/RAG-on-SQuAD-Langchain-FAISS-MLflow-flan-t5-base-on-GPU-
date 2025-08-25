import os
import time
import json
import math
from pathlib import Path
from typing import List, Dict, Tuple

import requests
import torch
import mlflow
import streamlit as st

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# LangChain (versions récentes)
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

EXPERIMENT_NAME = "RAG_QA"
mlflow.set_experiment(EXPERIMENT_NAME)
# -----------------------------
# Config générale & chemins
# -----------------------------
ROOT = Path(__file__).parent.resolve()
DATA_DIR = ROOT / "dataset"
DATA_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_DIR = ROOT / "mlruns"
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
mlflow.set_tracking_uri(MLFLOW_DIR.as_uri())

SQUAD_TRAIN_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"
SQUAD_DEV_URL   = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"

TRAIN_JSON = DATA_DIR / "train-v1.1.json"
DEV_JSON   = DATA_DIR / "dev-v1.1.json"

# Modèle de génération
GEN_MODEL_NAME = "google/flan-t5-base"

# Embeddings
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# -----------------------------
# Utils dataset: download & parse
# -----------------------------
def download_if_missing(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    dest.write_bytes(r.content)

def ensure_squad_local() -> Tuple[Path, Path]:
    download_if_missing(SQUAD_TRAIN_URL, TRAIN_JSON)
    download_if_missing(SQUAD_DEV_URL, DEV_JSON)
    return TRAIN_JSON, DEV_JSON

def parse_squad_paragraphs(json_path: Path) -> List[Dict]:
    """
    Retourne une liste de paragraphes :
    {
      "title": str,
      "context": str,
      "qas": [{"question":..., "answers":[{"text":...,"answer_start":...}], "id":...}, ...]
    }
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    out = []
    for article in data["data"]:
        title = article.get("title", "")
        for para in article["paragraphs"]:
            out.append({
                "title": title,
                "context": para["context"],
                "qas": para.get("qas", [])
            })
    return out

def parse_squad_dev_qas(json_path: Path) -> List[Dict]:
    """
    Retourne une liste de QA (dev) pour proposer des exemples dans l'UI :
    {
      "id": str,
      "title": str,
      "context": str,
      "question": str,
      "answers": [str, ...]
    }
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    out = []
    for article in data["data"]:
        title = article.get("title", "")
        for para in article["paragraphs"]:
            context = para["context"]
            for qa in para.get("qas", []):
                answers_txt = [a["text"] for a in qa.get("answers", [])]
                out.append({
                    "id": qa.get("id", ""),
                    "title": title,
                    "context": context,
                    "question": qa["question"],
                    "answers": answers_txt
                })
    return out

# -----------------------------
# Device / modèle génération
# -----------------------------
def get_torch_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

@st.cache_resource(show_spinner=False)
def load_generator():
    device = get_torch_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        GEN_MODEL_NAME,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None
    )
    gen = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
    )
    return gen

# -----------------------------
# Embeddings & FAISS index
# -----------------------------
@st.cache_resource(show_spinner=False)
def build_vectorstore(paragraphs: List[Dict]):
    """
    Indexe chaque paragraphe comme un Document.
    """
    embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    docs = []
    for i, p in enumerate(paragraphs):
        meta = {"title": p["title"], "pid": i}
        docs.append(Document(page_content=p["context"], metadata=meta))
    vectordb = FAISS.from_documents(docs, embedding=embedder)
    return vectordb

@st.cache_data(show_spinner=False)
def load_dev_examples(dev_json: Path) -> List[Dict]:
    return parse_squad_dev_qas(dev_json)

# -----------------------------
# RAG simple (retrieve -> prompt -> gen)
# -----------------------------
def format_docs(docs: List[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        parts.append(f"[{i}] (title: {d.metadata.get('title','')})\n{d.page_content}")
    return "\n\n".join(parts)

def build_prompt(query: str, contexts: str) -> str:
    return (
        "You are a helpful assistant. Use only the following context to answer the question.\n\n"
        f"Context:\n{contexts}\n\n"
        f"Question: {query}\n"
        "Answer in one or two concise sentences."
    )

def approximate_tokens(s: str) -> int:
    # approx 1 token ~= 4 chars (très approximatif)
    return max(1, math.ceil(len(s) / 4))

def rag_answer(
    gen_pipeline,
    vectordb: FAISS,
    query: str,
    k: int = 4,
    max_new_tokens: int = 128,
    temperature: float = 0.0
) -> Dict:
    t0 = time.time()
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(query)
    ctx = format_docs(docs)
    prompt = build_prompt(query, ctx)

    # génération
    out = gen_pipeline(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=temperature > 0.0,
        num_return_sequences=1,
    )[0]["generated_text"]

    latency = time.time() - t0
    # scores FAISS pas directement exposés; on logge juste la longueur/approx tokens
    metrics = {
        "latency_s": latency,
        "prompt_tokens_approx": approximate_tokens(prompt),
        "answer_tokens_approx": approximate_tokens(out),
        "k": k,
    }
    return {
        "answer": out,
        "contexts": docs,
        "metrics": metrics,
        "prompt": prompt,
    }

# -----------------------------
# MLflow logging helper
# -----------------------------
def log_mlflow_run(
    query: str,
    result: Dict,
    model_name: str,
    embedding_name: str,
    run_tag: str = "inference"
):
    with mlflow.start_run(run_name="RAG-QA"):
        mlflow.set_tag("stage", run_tag)
        mlflow.log_param("model", model_name)
        mlflow.log_param("embedding", embedding_name)
        mlflow.log_param("k", result["metrics"]["k"])
        mlflow.log_param("device", get_torch_device())
        mlflow.log_metric("latency_s", result["metrics"]["latency_s"])
        mlflow.log_metric("prompt_tokens_approx", result["metrics"]["prompt_tokens_approx"])
        mlflow.log_metric("answer_tokens_approx", result["metrics"]["answer_tokens_approx"])

        # log contexte brut pour audit
        ctx_payload = [
            {
                "rank": i + 1,
                "title": d.metadata.get("title", ""),
                "pid": d.metadata.get("pid"),
                "chunk_len": len(d.page_content),
            }
            for i, d in enumerate(result["contexts"])
        ]
        mlflow.log_text(json.dumps({
            "query": query,
            "answer": result["answer"],
            "prompt": result["prompt"],
            "contexts_meta": ctx_payload
        }, ensure_ascii=False, indent=2), artifact_file="rag_run.json")

# -----------------------------
# Streamlit App
# -----------------------------
st.set_page_config(page_title="Mini RAG (SQuAD) – LangChain/FAISS + MLflow", layout="wide")

st.title("🧠 Mini RAG sur SQuAD v1.1 (LangChain + FAISS + HF GPU)")

# 1) Garantir dataset local
ensure_squad_local()
train_paragraphs = parse_squad_paragraphs(TRAIN_JSON)
dev_examples = load_dev_examples(DEV_JSON)

# 2) Charger modèle & indexer
with st.spinner("Chargement du modèle de génération…"):
    generator = load_generator()
st.success(f"Modèle chargé: {GEN_MODEL_NAME} – device: {get_torch_device()}")

with st.spinner("Construction / chargement de l'index FAISS…"):
    vectordb = build_vectorstore(train_paragraphs)
st.success(f"Index prêt sur {len(train_paragraphs)} paragraphes.")

# Sidebar — options
st.sidebar.header("⚙️ Options")
top_k = st.sidebar.slider("Top-K (passages)", min_value=2, max_value=10, value=4, step=1)
max_new = st.sidebar.slider("Max new tokens", min_value=32, max_value=256, value=128, step=16)
temp = st.sidebar.slider("Température", min_value=0.0, max_value=1.0, value=0.0, step=0.1)

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Exemples (dev set)")
if dev_examples:
    ex = st.sidebar.selectbox(
        "Choisis un exemple (id) pour préremplir",
        options=[e["id"] for e in dev_examples[:500]],  # limiter pour perf UI
        index=0
    )
    if st.sidebar.button("Charger l'exemple"):
        sel = next((e for e in dev_examples if e["id"] == ex), None)
        if sel:
            st.session_state["prefill_q"] = sel["question"]
            st.session_state["prefill_ctx"] = sel["context"]
else:
    st.sidebar.info("Dev set non disponible.")

# Zone Q/A
prefill = st.session_state.get("prefill_q", "")
question = st.text_input("Pose ta question :", value=prefill, placeholder="e.g. Who founded the company X?")
go = st.button("🔎 Interroger")

if go and question.strip():
    with st.spinner("Recherche & génération…"):
        result = rag_answer(
            gen_pipeline=generator,
            vectordb=vectordb,
            query=question.strip(),
            k=top_k,
            max_new_tokens=max_new,
            temperature=temp
        )

    # Log MLflow
    log_mlflow_run(
        query=question.strip(),
        result=result,
        model_name=GEN_MODEL_NAME,
        embedding_name=EMBEDDING_MODEL_NAME,
        run_tag="interactive"
    )

    # Affichage
    st.subheader("🧩 Réponse")
    st.write(result["answer"])

    with st.expander("🔍 Passages récupérés"):
        for i, d in enumerate(result["contexts"], 1):
            st.markdown(f"**[{i}] {d.metadata.get('title','')}** — (pid={d.metadata.get('pid')})")
            st.write(d.page_content)

    with st.expander("📊 Métriques"):
        st.json(result["metrics"])

    with st.expander("📝 Prompt complet"):
        st.code(result["prompt"])

else:
    st.info("Entre une question ou choisis un exemple dans la sidebar, puis clique sur **🔎 Interroger**.")

st.caption(
    "Tracking local MLflow (./mlruns). Lance le UI MLflow avec :  `mlflow ui --backend-store-uri mlruns`"
)