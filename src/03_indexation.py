"""
Phase 4 : Indexation (embeddings local + Chroma vector DB)
Pour chaque document :
- Chunking texte en segments 500-800 tokens
- Embeddings via sentence-transformers (modele local, multilangue FR)
- Stockage dans Chroma local avec metadonnees (categories, type, sujet, etc.)
"""
import json
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from tqdm import tqdm


MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Decoupe text en chunks de chunk_size mots avec overlap."""
    if not text or text.startswith("__ERROR"):
        return []
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def main(documents_file: str, classifications_file: str, chroma_dir: str):
    print(f"[Chargement] {documents_file}")
    docs_data = json.loads(Path(documents_file).read_text(encoding="utf-8"))

    classifications_lookup = {}
    if Path(classifications_file).exists():
        print(f"[Chargement] {classifications_file}")
        class_data = json.loads(Path(classifications_file).read_text(encoding="utf-8"))
        for c in class_data["classifications"]:
            classifications_lookup[c.get("_filepath")] = c

    print(f"[Modele embeddings] {MODEL_NAME}")
    print("Telechargement modele si premier usage (peut prendre 1-2 min)...")
    model = SentenceTransformer(MODEL_NAME)

    print(f"[Chroma DB] {chroma_dir}")
    client = chromadb.PersistentClient(path=chroma_dir, settings=Settings(anonymized_telemetry=False))
    try:
        client.delete_collection("bible_cabinet")
    except Exception:
        pass
    collection = client.create_collection(
        name="bible_cabinet",
        metadata={"description": "Bible Cabinet Maman - droit immobilier"}
    )

    documents = docs_data["documents"]
    print(f"\n[Indexation] {len(documents)} documents source...")

    all_ids = []
    all_chunks = []
    all_metas = []

    for doc in tqdm(documents, desc="Chunking"):
        if doc.get("has_error"):
            continue
        text = doc.get("text_full", "")
        chunks = chunk_text(text)
        if not chunks:
            continue

        cls = classifications_lookup.get(doc.get("filepath"), {})

        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc['relative_path']}__chunk{i}".replace("\\", "/")
            all_ids.append(chunk_id)
            all_chunks.append(chunk)
            all_metas.append({
                "filepath": doc["filepath"],
                "filename": doc["filename"],
                "relative_path": doc["relative_path"],
                "category_main": doc.get("category_main") or "",
                "category_sub": doc.get("category_sub") or "",
                "category_sub2": doc.get("category_sub2") or "",
                "extension": doc["extension"],
                "chunk_index": i,
                "chunk_total": len(chunks),
                "type_document": cls.get("type_document") or "",
                "sujet_principal": cls.get("sujet_principal") or "",
                "sous_categorie": cls.get("sous_categorie") or "",
                "date_document": cls.get("date_document") or "",
                "juridiction": cls.get("juridiction") or "",
            })

    print(f"\n[Total chunks] {len(all_chunks)}")
    print(f"[Generation embeddings...]")

    batch_size = 64
    embeddings = []
    for i in tqdm(range(0, len(all_chunks), batch_size), desc="Embeddings"):
        batch = all_chunks[i:i + batch_size]
        batch_emb = model.encode(batch, show_progress_bar=False, normalize_embeddings=True)
        embeddings.extend(batch_emb.tolist())

    print(f"\n[Insertion dans Chroma...]")
    chroma_batch = 500
    for i in tqdm(range(0, len(all_ids), chroma_batch), desc="Chroma insert"):
        collection.add(
            ids=all_ids[i:i + chroma_batch],
            documents=all_chunks[i:i + chroma_batch],
            metadatas=all_metas[i:i + chroma_batch],
            embeddings=embeddings[i:i + chroma_batch],
        )

    print(f"\n[OK] Indexation terminee")
    print(f"   Documents indexes : {len(set(m['filepath'] for m in all_metas))}")
    print(f"   Chunks totaux : {len(all_chunks)}")
    print(f"   Stockage : {chroma_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        documents_file = "../data/documents.json"
        classifications_file = "../data/classifications.json"
        chroma_dir = "../data/chroma_db"
    else:
        documents_file = sys.argv[1]
        classifications_file = sys.argv[2] if len(sys.argv) > 2 else "../data/classifications.json"
        chroma_dir = sys.argv[3] if len(sys.argv) > 3 else "../data/chroma_db"
    main(documents_file, classifications_file, chroma_dir)
