"""
Phase 1+2 : Discovery + extraction texte
Walks tous les fichiers .pdf .docx .doc, extrait texte + métadonnées.
Préserve la structure de catégories existante de maman.
"""
import json
import sys
from pathlib import Path
from datetime import datetime

import pdfplumber
import docx
import docx2txt
from tqdm import tqdm


def extract_pdf(filepath: Path) -> str:
    try:
        with pdfplumber.open(filepath) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
            return "\n\n".join(pages).strip()
    except Exception as e:
        return f"__ERROR_PDF__: {e}"


def extract_docx(filepath: Path) -> str:
    try:
        doc = docx.Document(filepath)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
    except Exception as e:
        return f"__ERROR_DOCX__: {e}"


def extract_doc(filepath: Path) -> str:
    try:
        text = docx2txt.process(str(filepath))
        return text.strip() if text else ""
    except Exception as e:
        return f"__ERROR_DOC__: {e}"


def extract_text(filepath: Path) -> str:
    ext = filepath.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(filepath)
    elif ext == ".docx":
        return extract_docx(filepath)
    elif ext == ".doc":
        return extract_doc(filepath)
    return "__UNSUPPORTED_FORMAT__"


def get_metadata(filepath: Path, root: Path) -> dict:
    relative = filepath.relative_to(root)
    parts = list(relative.parts)
    return {
        "filepath": str(filepath),
        "filename": filepath.name,
        "relative_path": str(relative),
        "category_main": parts[0] if len(parts) > 0 else None,
        "category_sub": parts[1] if len(parts) > 1 else None,
        "category_sub2": parts[2] if len(parts) > 2 else None,
        "extension": filepath.suffix.lower(),
        "size_bytes": filepath.stat().st_size,
    }


def main(source_dir: str, output_file: str):
    root = Path(source_dir)
    if not root.exists():
        print(f"ERROR: {source_dir} n'existe pas")
        sys.exit(1)

    extensions = {".pdf", ".docx", ".doc"}
    files = [f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in extensions]

    print(f"\n[Source] {root}")
    print(f"[Fichiers detectes] {len(files)}")
    print(f"   .pdf  : {sum(1 for f in files if f.suffix.lower() == '.pdf')}")
    print(f"   .docx : {sum(1 for f in files if f.suffix.lower() == '.docx')}")
    print(f"   .doc  : {sum(1 for f in files if f.suffix.lower() == '.doc')}")

    categories = {}
    for f in files:
        try:
            cat = f.relative_to(root).parts[0]
            categories[cat] = categories.get(cat, 0) + 1
        except Exception:
            pass
    print("\n[Repartition par categorie principale]")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"   {count:4d}  {cat}")

    print("\n[Extraction du texte de tous les fichiers...]")
    documents = []
    errors = []
    for f in tqdm(files, desc="Extraction"):
        try:
            text = extract_text(f)
            meta = get_metadata(f, root)
            meta["text_length"] = len(text)
            meta["has_error"] = text.startswith("__ERROR")
            meta["text_preview"] = text[:500] if not meta["has_error"] else ""
            meta["text_full"] = text
            documents.append(meta)
            if meta["has_error"]:
                errors.append({"file": str(f), "error": text})
        except Exception as e:
            errors.append({"file": str(f), "error": str(e)})

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "extracted_at": datetime.now().isoformat(),
        "source_dir": str(root),
        "stats": {
            "total_files": len(files),
            "successful": len([d for d in documents if not d["has_error"]]),
            "errors": len(errors),
            "categories": categories,
        },
        "documents": documents,
        "errors": errors,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[OK] Extraction terminee")
    print(f"   Reussites : {payload['stats']['successful']}/{len(files)}")
    print(f"   Erreurs   : {len(errors)}")
    print(f"   Sortie    : {output_path}")
    if errors:
        print("\n[Erreurs detaillees (5 premieres)]")
        for e in errors[:5]:
            print(f"   - {e['file']}: {e['error'][:100]}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage : python 01_discovery_extraction.py <source_dir> [output_file]")
        print("Exemple : python 01_discovery_extraction.py D:/ ../data/documents.json")
        sys.exit(1)
    source = sys.argv[1]
    output = sys.argv[2] if len(sys.argv) > 2 else "../data/documents.json"
    main(source, output)
