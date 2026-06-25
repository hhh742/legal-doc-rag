# Legal Document Intelligence (RAG)

A semantic search and Q&A system for a law firm: it indexes hundreds of legal
documents and answers questions in plain language, **with source citations**.

The real value isn't generic RAG — it's the **classification engine that encodes a
domain expert's actual methodology** (document types, naming conventions). It
classifies and names each file the way the professional would, so the corpus stays
organized the way the firm already thinks.

## Pipeline
```
1. discovery_extraction  ──►  read + extract text from source documents
2. classification        ──►  expert-calibrated taxonomy (document type + naming)
3. indexation            ──►  embeddings + vector store (ChromaDB)
4. app                   ──►  semantic search + Q&A with cited sources
```
Each stage is a standalone script in `src/`, so the pipeline is inspectable and
re-runnable end to end.

## Stack
Python · Claude API (Haiku + Sonnet) · ChromaDB · sentence-transformers · Streamlit

## Run
```bash
pip install -r requirements.txt
# place your own documents in a local data/ folder (not included)
python src/01_discovery_extraction.py
python src/02_classification.py
python src/03_indexation.py
streamlit run src/04_app.py
```

## Privacy
**Local-first, privacy by design.** No client documents are included in this repo —
the `data/` folder (source documents, extracted JSON) is intentionally excluded.
Bring your own corpus.
