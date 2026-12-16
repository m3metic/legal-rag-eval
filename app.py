"""Demo: ask about ADGM financial regulations. Run with:  streamlit run app.py

Search works anywhere. Written answers need Ollama running with the Granite model;
without it the app shows the passages found. The app calls no paid API.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))  # so a hosted copy works without installing the package

from legalrag.answering import LABELS, write_answer
from legalrag.datasets.obliqa import ObliQA
from legalrag.llm import LLM, ollama_models
from legalrag.retrievers import BM25Retriever

DATA = ROOT / "data/raw/ObliQADataset"
DATA_URL = "https://github.com/RegNLP/ObliQADataset.git"
MODEL = "granite4.2:3b"
EXAMPLES = [
    "When must a firm notify the Regulator about a change in its senior management?",
    "What records must be kept for anti-money laundering purposes, and for how long?",
    "What must a firm do before outsourcing a material function?",
]


@st.cache_resource(show_spinner="Loading the 40 regulations...")
def load():
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", DATA_URL, str(DATA)], check=True)
    chunks = ObliQA(DATA).chunks()
    retriever = BM25Retriever()
    retriever.index(chunks)
    return retriever, {c.chunk_id: c.text for c in chunks}


def plain(text: str) -> str:
    """Regulation text contains $ signs, which Streamlit would otherwise read as maths."""
    return text.replace("$", "\\$")


def show_passages(passages: list[tuple[str, str]], marked: set[int], label: str) -> None:
    for n, (cid, text) in enumerate(passages, 1):
        doc, section = cid.split("::", 1)
        note = f"  ·  {label}" if n in marked else ""
        with st.expander(f"[{n}] Document {doc}, {section}{note}", expanded=n in marked):
            st.write(plain(text))


st.set_page_config(page_title="ADGM regulation search", page_icon="⚖️")
st.title("Ask the ADGM regulations")
st.caption("Searches 40 Abu Dhabi Global Market financial regulations. A research demo, not legal advice.")

retriever, texts = load()
tab_ask, tab_results = st.tabs(["Ask", "Evaluated answers"])

with tab_ask:
    example = st.selectbox("Example questions", EXAMPLES)
    question = st.text_input("Or type your own", max_chars=500).strip() or example
    k = st.slider("Passages to use", 3, 10, 5)
    if st.button("Search", type="primary"):
        context = [c for c, score in retriever.search(question, k) if score > 0]
        cited: set[int] = set()
        if not context:
            st.warning("No passage matches those words. Try different wording.")
        elif MODEL in ollama_models():
            try:
                with st.spinner("Granite is writing an answer..."):
                    answer, numbers, abstained = write_answer(
                        LLM(f"ollama:{MODEL}", max_tokens=800), question, context
                    )
            except (OSError, RuntimeError) as exc:
                st.error(f"Granite could not answer: {exc}")
            else:
                cited = set(numbers)
                if abstained:
                    st.info("Granite says these passages do not answer the question.")
                else:
                    st.markdown(plain(answer))
                    if not cited:
                        st.warning("This answer cites no passage, so treat it as unsupported.")
                    if any(not 1 <= n <= len(context) for n in cited):
                        st.warning("This answer cites a passage it was not shown.")
        else:
            st.info(f"Showing search results only: written answers need Ollama running with `{MODEL}`.")
        if context:
            st.subheader("Passages found")
            show_passages([(c.chunk_id, c.text) for c in context], cited, "cited")

with tab_results:
    runs = sorted(p.parent for p in ROOT.glob("results/*/answer_metrics.json"))
    runs = [r for r in runs if (r / "answers.jsonl").exists()]
    if not runs:
        st.info("No answer run saved yet. Create one with `python -m legalrag answer <config>`.")
    else:
        run = st.selectbox("Run", runs, format_func=lambda p: p.name)
        summary = json.loads((run / "answer_metrics.json").read_text(encoding="utf-8"))
        st.caption(f"{summary['n_questions']} questions · answers written by {summary['generator']}")
        scores = [
            {"Measure": label, "Score": f"{summary['metrics'][key]:.0%}"}
            for key, label in LABELS.items()
            if summary["metrics"].get(key) is not None
        ]
        st.dataframe(scores, hide_index=True, width="stretch")
        rows = [json.loads(line) for line in (run / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
        i = st.selectbox("Question", range(len(rows)), format_func=lambda j: rows[j]["question"])
        row = rows[i]
        st.markdown(plain(row["answer"]))
        st.subheader("Passages the writer was shown")
        correct = {n for n, cid in enumerate(row["context"], 1) if cid in row["gold"]}
        show_passages([(cid, texts.get(cid, "")) for cid in row["context"]], correct, "correct")
        missed = [cid for cid in row["gold"] if cid not in row["context"]]
        if missed:
            st.warning("Correct passages the search missed: " + ", ".join(missed))
