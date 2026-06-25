"""
Phase 5 : Interface Streamlit
App web locale (http://localhost:8501) avec :
- Recherche semantique dans la bible
- Filtres par categorie / type de document
- Affichage des resultats avec extraits + ouverture du fichier original
- Mode Q&A avec Claude qui synthetise une reponse
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings
import streamlit as st
from sentence_transformers import SentenceTransformer
from anthropic import Anthropic


CHROMA_DIR = str(Path(__file__).parent.parent / "data" / "chroma_db")
MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"

SYSTEM_PROMPT_QA = """Tu es l'assistant IA de Maitre [Mere de Paul], avocate specialisee en droit immobilier (baux commerciaux, baux d'habitation, copropriete, cession fonds de commerce).

Tu reponds aux questions a partir UNIQUEMENT des extraits de la "Bible" du cabinet fournis ci-dessous.

REGLES STRICTES:
1. Si la reponse n'est PAS dans les extraits, dis-le clairement: "Je n'ai pas trouve d'element pertinent dans ta Bible."
2. Cite TOUJOURS la source (nom du fichier) pour chaque element de reponse.
3. Sois RIGOUREUSE: cite les articles de loi precis, les decisions, les dates.
4. Structure ta reponse en 3 parties si pertinent:
   - SITUATION (resume du contexte)
   - DROIT APPLICABLE (articles + jurisprudence pertinente trouvees dans la Bible)
   - RECOMMANDATION (ou prochaine etape si applicable)
5. Ton: rigoureux, accessible, jamais d'incertitude vague.

EXTRAITS DE LA BIBLE PERTINENTS POUR LA QUESTION:
{contexts}

QUESTION:
{question}

Reponds maintenant."""


@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)


@st.cache_resource
def load_chroma():
    client = chromadb.PersistentClient(path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False))
    return client.get_collection("bible_cabinet")


def open_file(filepath: str):
    if sys.platform == "win32":
        os.startfile(filepath)
    elif sys.platform == "darwin":
        subprocess.run(["open", filepath])
    else:
        subprocess.run(["xdg-open", filepath])


def search(collection, model, query: str, n_results: int = 10, filters: dict = None) -> dict:
    query_embedding = model.encode([query], normalize_embeddings=True)[0].tolist()
    where = filters if filters else None
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where,
    )


def get_unique_metadata_values(collection, field: str) -> list[str]:
    all_metas = collection.get()["metadatas"]
    values = set(m.get(field, "") for m in all_metas if m.get(field))
    return sorted(v for v in values if v)


def ask_claude(question: str, contexts: list[str], api_key: str) -> str:
    client = Anthropic(api_key=api_key)
    contexts_str = "\n\n---\n\n".join(contexts)
    prompt = SYSTEM_PROMPT_QA.format(contexts=contexts_str, question=question)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def main():
    st.set_page_config(page_title="Bible Cabinet", page_icon="[B]", layout="wide")
    st.title("Bible Cabinet - Recherche IA")
    st.caption("Cabinet Maitre [Mere] - droit immobilier")

    try:
        model = load_model()
        collection = load_chroma()
    except Exception as e:
        st.error(f"Erreur de chargement: {e}")
        st.info("Verifie que les Phases 1, 2 et 3 ont ete executees (data/documents.json + data/chroma_db doivent exister).")
        return

    with st.sidebar:
        st.header("Filtres")
        all_categories = get_unique_metadata_values(collection, "category_main")
        selected_cats = st.multiselect("Categorie principale", all_categories)

        all_types = get_unique_metadata_values(collection, "type_document")
        selected_types = st.multiselect("Type de document", all_types) if all_types else []

        n_results = st.slider("Nombre de resultats", 3, 30, 10)

        st.markdown("---")
        st.subheader("Mode")
        qa_mode = st.checkbox("Mode Q&A (Claude genere une synthese)", value=False)
        api_key_input = ""
        if qa_mode:
            api_key_input = st.text_input("Cle API Anthropic", type="password", value=os.environ.get("ANTHROPIC_API_KEY", ""))

    query = st.text_input(
        "Que cherches-tu ?",
        placeholder="ex: template d'assignation pour bailleur impaye / arrets recents sur clause resolutoire / deplafonnement loyer commercial...",
    )

    if not query:
        st.info("Tape ta question ou ta recherche dans la barre ci-dessus. Tu peux filtrer par categorie dans la sidebar de gauche.")
        return

    filters = {}
    if selected_cats:
        filters = {"category_main": {"$in": selected_cats}} if len(selected_cats) > 1 else {"category_main": selected_cats[0]}
    if selected_types:
        type_filter = {"type_document": {"$in": selected_types}} if len(selected_types) > 1 else {"type_document": selected_types[0]}
        filters = {"$and": [filters, type_filter]} if filters else type_filter

    with st.spinner("Recherche en cours..."):
        results = search(collection, model, query, n_results=n_results, filters=filters if filters else None)

    if not results["ids"][0]:
        st.warning("Aucun resultat trouve. Essaie d'elargir la recherche ou de modifier les filtres.")
        return

    if qa_mode and api_key_input:
        st.subheader("Synthese IA")
        with st.spinner("Claude reflechit..."):
            contexts = []
            for i in range(len(results["documents"][0])):
                meta = results["metadatas"][0][i]
                chunk = results["documents"][0][i]
                contexts.append(f"[Source: {meta['filename']}]\n{chunk}")
            try:
                synthesis = ask_claude(query, contexts, api_key_input)
                st.markdown(synthesis)
                st.markdown("---")
            except Exception as e:
                st.error(f"Erreur Claude: {e}")

    st.subheader(f"Documents pertinents ({len(results['ids'][0])} resultats)")

    seen_files = set()
    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        chunk = results["documents"][0][i]
        distance = results["distances"][0][i] if "distances" in results else 0
        score = 1 - distance

        if meta["filepath"] in seen_files:
            continue
        seen_files.add(meta["filepath"])

        with st.container():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**{meta['filename']}**")
                st.caption(f"Categorie: {meta['category_main']} > {meta['category_sub']} {' > ' + meta['category_sub2'] if meta.get('category_sub2') else ''}")
                if meta.get("type_document"):
                    st.caption(f"Type: {meta['type_document']} | Sujet: {meta.get('sujet_principal', '')}")
                st.text(chunk[:500] + ("..." if len(chunk) > 500 else ""))
            with col2:
                st.metric("Pertinence", f"{score:.0%}")
                if st.button("Ouvrir", key=f"open_{i}"):
                    try:
                        open_file(meta["filepath"])
                        st.success("Ouvert")
                    except Exception as e:
                        st.error(f"Erreur: {e}")
            st.markdown("---")


if __name__ == "__main__":
    main()
