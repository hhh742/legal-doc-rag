"""
Phase 3 : Classification par Claude
Pour chaque document, Claude détermine:
- Type précis (decision_justice, template_acte, contrat, etc.)
- Métadonnées (date, juridiction, sujet, parties)
- Suggestion de nom propre
"""
import json
import os
import sys
import time
from pathlib import Path

from anthropic import Anthropic
from tqdm import tqdm


CLASSIFICATION_PROMPT = """Tu es un assistant juridique spécialisé en droit immobilier français (baux commerciaux, droit de la propriété, copropriété, baux d'habitation).

Analyse l'extrait de document ci-dessous et retourne UN OBJET JSON STRICT avec les champs suivants :

{
  "type_document": "<une valeur parmi : decision_justice | template_acte | template_courrier | contrat | piece_dossier | consultation_note | doctrine | correspondance | rapport_expertise | calcul_outil | autre>",
  "confidence": "<high | medium | low>",
  "date_document": "<YYYY-MM-DD ou null si non identifiable>",
  "juridiction": "<ex: Cass 3e civ | CA Paris | TGI Paris | null>",
  "numero_pourvoi": "<numéro de pourvoi/RG si présent, ou null>",
  "parties_anonymisees": "<ex: 'Société X c/ Bailleur Y' ou null>",
  "sujet_principal": "<3-7 mots-clés décrivant le sujet>",
  "sous_categorie": "<ex pour baux co: 'déplafonnement', 'clause résolutoire', 'congé', 'cession droit au bail', etc.>",
  "articles_cites": ["<articles de loi cités, ex 'L145-1', 'L145-9'>"],
  "filename_propre": "<nom de fichier propre au format: YYYY-MM-DD_TYPE_JURIDICTION_SUJET.ext (ou Sans-Date si pas de date)>",
  "resume_court": "<2-3 phrases qui résument le contenu pour aider à retrouver ce doc>"
}

CONTEXTE déjà connu sur le document (à ne PAS deviner, à utiliser comme référence) :
- Catégorie principale : {category_main}
- Sous-catégorie (dossier) : {category_sub}
- Sous-sous-catégorie : {category_sub2}
- Extension : {extension}
- Nom de fichier actuel : {filename}

EXTRAIT DU DOCUMENT (premières 3000 caractères) :
---
{text_excerpt}
---

Réponds UNIQUEMENT avec le JSON, rien d'autre. Pas de markdown, pas de ```."""


def classify_document(client: Anthropic, doc: dict) -> dict:
    text = doc.get("text_full", "")
    if not text or doc.get("has_error"):
        return {"error": "no_text_or_extraction_error"}

    excerpt = text[:3000]

    prompt = CLASSIFICATION_PROMPT.format(
        category_main=doc.get("category_main") or "N/A",
        category_sub=doc.get("category_sub") or "N/A",
        category_sub2=doc.get("category_sub2") or "N/A",
        extension=doc.get("extension"),
        filename=doc.get("filename"),
        text_excerpt=excerpt,
    )

    try:
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()
        result = json.loads(raw)
        result["_tokens_input"] = response.usage.input_tokens
        result["_tokens_output"] = response.usage.output_tokens
        return result
    except json.JSONDecodeError as e:
        return {"error": f"json_decode: {e}", "raw_response": raw[:500] if 'raw' in locals() else ""}
    except Exception as e:
        return {"error": f"api_error: {e}"}


def main(input_file: str, output_file: str, limit: int = None):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR : variable d'environnement ANTHROPIC_API_KEY non définie")
        print("Sur Windows PowerShell : $env:ANTHROPIC_API_KEY='ta-cle'")
        sys.exit(1)

    client = Anthropic(api_key=api_key)

    data = json.loads(Path(input_file).read_text(encoding="utf-8"))
    documents = data["documents"]

    if limit:
        documents = documents[:limit]
        print(f"⚠️  Mode test : limité à {limit} documents")

    print(f"\n🧠 Classification de {len(documents)} documents via Claude Haiku...")

    classifications = []
    total_tokens_in = 0
    total_tokens_out = 0

    for doc in tqdm(documents, desc="Classification"):
        result = classify_document(client, doc)
        result["_source_file"] = doc.get("filename")
        result["_filepath"] = doc.get("filepath")
        result["_relative_path"] = doc.get("relative_path")
        classifications.append(result)

        total_tokens_in += result.get("_tokens_input", 0)
        total_tokens_out += result.get("_tokens_output", 0)

        time.sleep(0.05)

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classified_at": json.loads(json.dumps(data["extracted_at"])),
        "stats": {
            "total": len(classifications),
            "errors": sum(1 for c in classifications if "error" in c),
            "tokens_input": total_tokens_in,
            "tokens_output": total_tokens_out,
            "estimated_cost_eur": round((total_tokens_in / 1_000_000 * 0.25 + total_tokens_out / 1_000_000 * 1.25) * 0.95, 4),
        },
        "classifications": classifications,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n✅ Classification terminée")
    print(f"   Documents traités : {len(classifications)}")
    print(f"   Erreurs : {payload['stats']['errors']}")
    print(f"   Tokens IN : {total_tokens_in:,}")
    print(f"   Tokens OUT : {total_tokens_out:,}")
    print(f"   Coût estimé : ~{payload['stats']['estimated_cost_eur']}€")
    print(f"   Sortie : {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python 02_classification.py <input.json> [output.json] [--limit N]")
        print("Exemple : python 02_classification.py ../data/documents.json ../data/classifications.json --limit 10")
        sys.exit(1)
    input_f = sys.argv[1]
    output_f = "../data/classifications.json"
    limit = None
    for i, arg in enumerate(sys.argv[2:], start=2):
        if arg == "--limit" and i + 1 < len(sys.argv):
            limit = int(sys.argv[i + 1])
        elif not arg.startswith("--") and "json" in arg:
            output_f = arg
    main(input_f, output_f, limit)
