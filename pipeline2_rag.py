"""
Pipeline 2 – Inbuilt Doctor Knowledge Base (RAG)
==================================================
Uses the structured clinical RAG dataset in `rag-only`:
  - 1,520 curated fetal ultrasound records across views, findings, diseases,
    workflows, cases, and media.
  - Linked to 1,445 evidence excerpts and 68 primary clinical sources
    (including ISUOG Practice Guidelines: Carvalho 2023, Yoo, Tegnander, Paladini).

Retrieval Architecture:
  1. Direct SQLite FTS5 (Instant, zero-dependency, local BM25 ranking across records,
     evidence, and guideline citations in `rag-only/indexes/kb.sqlite`).
  2. Local ChromaDB (Semantic vector search over structured clinical chunks with
     OpenAI text-embedding-3-small).
  3. OpenAI Vector Store (Production cloud index via OpenAI Files API).
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image

load_dotenv()

# ── Paths & Configuration ──────────────────────────────────────────────────
BASE_DIR          = Path(__file__).parent.resolve()
RAG_DIR           = Path(os.getenv("RAG_DIR", str(BASE_DIR / "rag-only")))
RECORDS_DIR       = RAG_DIR / "records"
INDEXES_DIR       = RAG_DIR / "indexes"
DB_PATH           = INDEXES_DIR / "kb.sqlite"
COMPILED_KB_PATH  = RAG_DIR / "fetal_cardiac_rag_knowledge_base.md"

OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
EMBED_MODEL       = "text-embedding-3-small"
FAISS_DIR         = BASE_DIR / "faiss_db"
FAISS_INDEX_PATH  = FAISS_DIR / "rag.index"
FAISS_CHUNKS_PATH = FAISS_DIR / "chunks.jsonl"
FAISS_MANIFEST_PATH = FAISS_DIR / "manifest.json"
CHROMA_DIR        = str(BASE_DIR / "chroma_db")
CHROMA_COLLECTION = "fetal_rag_kb"
TOP_K             = 4
VS_NAME           = "fetal_cardiac_rag_kb"
VS_ID_ENV         = "OPENAI_VECTOR_STORE_ID"

client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

# In-memory caches for fast clinical citation resolution and FAISS search
_sources_cache: Optional[dict[str, dict]] = None
_evidence_cache: Optional[dict[str, dict]] = None
_faiss_lock = threading.Lock()
_faiss_index_cache = None
_faiss_chunks_cache: Optional[list[dict]] = None
_img_index_lock = threading.Lock()
_img_faiss_index_cache = None
_img_meta_cache: Optional[list[dict[str, str]]] = None


# ── Metadata Loading Helpers ───────────────────────────────────────────────
def load_sources_and_evidence(rag_dir: Path | str = RAG_DIR) -> tuple[dict[str, dict], dict[str, dict]]:
    """Load sources.jsonl and evidence.jsonl into memory for fast citation lookups."""
    global _sources_cache, _evidence_cache
    if _sources_cache is not None and _evidence_cache is not None:
        return _sources_cache, _evidence_cache

    rdir = Path(rag_dir)
    src_path = rdir / "records" / "sources.jsonl"
    ev_path = rdir / "records" / "evidence.jsonl"

    sources: dict[str, dict] = {}
    if src_path.exists():
        with open(src_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    sources[item.get("paper_id", "")] = item

    evidence: dict[str, dict] = {}
    if ev_path.exists():
        with open(ev_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    item = json.loads(line)
                    evidence[item.get("evidence_id", "")] = item

    _sources_cache = sources
    _evidence_cache = evidence
    return _sources_cache, _evidence_cache


# ── Knowledge Base Compilation Helper ──────────────────────────────────────
def compile_rag_knowledge_base(data_dir: Path | str = RAG_DIR) -> Path:
    """
    Compiles all structured records from `rag-only` into a comprehensive,
    human- and LLM-readable Markdown knowledge base.
    Used for OpenAI Vector Store uploads and local inspections.
    """
    rdir = Path(data_dir)
    out_path = rdir / "fetal_cardiac_rag_knowledge_base.md"
    sources, evidence = load_sources_and_evidence(rdir)

    lines = [
        "# CLINICAL KNOWLEDGE BASE: FETAL ULTRASOUND SCREENING & CARDIAC ANATOMY",
        "Source: ISUOG Practice Guidelines (Carvalho 2023) and Multi-Institutional Ultrasound Archive.",
        "",
        "---",
        ""
    ]

    record_files = [
        ("views.jsonl", "1. STANDARD ULTRASOUND VIEWS & ANATOMICAL PLANES"),
        ("workflows.jsonl", "2. CLINICAL WORKFLOWS & SCREENING PROTOCOLS"),
        ("diseases.jsonl", "3. CONGENITAL HEART DISEASES & PATHOLOGIES"),
        ("findings.jsonl", "4. SONOGRAPHIC FINDINGS & DIAGNOSTIC FEATURES"),
        ("cases.jsonl", "5. CLINICAL CASES & SONOGRAPHIC PRESENTATIONS"),
        ("media.jsonl", "6. ULTRASOUND IMAGING SCANS & FIGURE EVIDENCE"),
    ]

    for rf, section_title in record_files:
        path = rdir / "records" / rf
        if not path.exists():
            continue

        lines.append(f"## {section_title}")
        lines.append("")

        with open(path, "r", encoding="utf-8") as f:
            for l in f:
                l = l.strip()
                if not l:
                    continue
                rec = json.loads(l)
                label = rec.get("label", "Record")
                kind = rf.split(".")[0].rstrip("s")
                lines.append(f"### [{kind.upper()}] {label}")

                meta = []
                if "modality" in rec: meta.append(f"**Modality**: {rec['modality']}")
                if "gestational_age" in rec: meta.append(f"**Gestational Age**: {rec['gestational_age']}")
                if "caption" in rec: meta.append(f"**Scan Caption**: {rec['caption']}")
                if "demonstrated_findings" in rec:
                    meta.append(f"**Demonstrated Findings**: {', '.join(rec['demonstrated_findings'])}")
                if meta:
                    lines.append(" - " + " | ".join(meta))

                for c in rec.get("claims", []):
                    pred = c.get("predicate", "").replace("_", " ").title()
                    val = c.get("value", "")
                    if isinstance(val, list):
                        val = ", ".join(str(v) for v in val)
                    lines.append(f"- **{pred}**: {val}")

                # Linked evidence excerpt
                ev_excerpts = []
                for eid in rec.get("evidence_ids", []):
                    if eid in evidence:
                        ev = evidence[eid]
                        text = ev.get("original_excerpt") or ev.get("paraphrase_en")
                        if text:
                            ev_excerpts.append(text)
                if ev_excerpts:
                    lines.append(f"- **Clinical Evidence**: *\"{ev_excerpts[0]}\"*")

                # Linked citation
                cits = []
                for pid in rec.get("source_paper_ids", []):
                    if pid in sources:
                        s = sources[pid]
                        author = s.get("authors", ["Unknown"])[0]
                        cits.append(f"{author} et al. ({s.get('year', '')}), *{s.get('title', '')}* [{s.get('journal', '')}]")
                if cits:
                    lines.append(f"- **Guideline / Reference Citation**: {'; '.join(cits[:2])}")

                lines.append("")

    # Full Bibliography
    lines.append("## 7. PRIMARY CLINICAL SOURCES & GUIDELINE BIBLIOGRAPHY")
    lines.append("")
    for pid, s in sources.items():
        authors = ", ".join(s.get("authors", []))
        lines.append(f"- **[{s.get('year', '')}] {s.get('title', '')}**")
        lines.append(f"  Authors: {authors}")
        lines.append(f"  Journal: {s.get('journal', '')} | DOI: {s.get('doi', 'N/A')}")
        lines.append("")

    content = "\n".join(lines)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"[RAG] Compiled knowledge base generated at: {out_path} ({len(content):,} chars)")
    return out_path


# ── Chunk Generator for Vector Indexes ─────────────────────────────────────
def _format_citations(paper_ids: list[str], sources: dict[str, dict]) -> list[str]:
    cits: list[str] = []
    for pid in paper_ids:
        s = sources.get(pid)
        if not s:
            continue
        first_author = (s.get("authors") or ["Unknown"])[0]
        cits.append(f"{first_author} et al. ({s.get('year', '')}), \"{s.get('title', '')}\" [{s.get('journal', '')}]")
    return cits


def load_clinical_chunks(data_dir: Path | str = RAG_DIR) -> list[tuple[str, str, dict]]:
    """
    Produce rich structured clinical chunks across ALL files in `rag-only/`:
      - `views.jsonl`, `diseases.jsonl`, `findings.jsonl`, `workflows.jsonl`, `cases.jsonl`, `media.jsonl`
      - `evidence.jsonl` (all linked guideline & primary-study excerpts)
      - `relationships.jsonl` (all typed knowledge-graph links resolved with record labels)
      - `sources.jsonl` (full bibliography metadata)
      - `readme.md` (dataset scope and provenance overview)
    Returns list of `(chunk_id, chunk_text, metadata_dict)`.
    """
    global _sources_cache, _evidence_cache
    _sources_cache = None
    _evidence_cache = None

    rdir = Path(data_dir)
    sources, evidence = load_sources_and_evidence(rdir)
    chunks: list[tuple[str, str, dict]] = []
    id_to_summary: dict[str, str] = {}

    core_files = ["views.jsonl", "diseases.jsonl", "findings.jsonl", "workflows.jsonl", "cases.jsonl", "media.jsonl"]

    # 1. Index all 1,520 core clinical & media records
    for rf in core_files:
        path = rdir / "records" / rf
        if not path.exists():
            continue
        kind = rf.split(".")[0]

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rid = rec.get("id", f"{kind}_{len(chunks)}")
                label = rec.get("label", "Record")
                id_to_summary[rid] = f"[{kind.upper()}] {label}"

                claims_text = []
                for c in rec.get("claims", []):
                    pred = c.get("predicate", "").replace("_", " ").title()
                    val = c.get("value", "")
                    if isinstance(val, list):
                        val = ", ".join(str(v) for v in val)
                    claims_text.append(f"- {pred}: {val}")

                extra = []
                if "modality" in rec:
                    extra.append(f"Modality: {rec['modality']}")
                if "gestational_age" in rec:
                    extra.append(f"Gestational age: {rec['gestational_age']}")
                if "gestational_age_context" in rec:
                    extra.append(f"GA context: {rec['gestational_age_context']}")
                if "caption" in rec:
                    extra.append(f"Caption: {rec['caption']}")
                if "asset_path" in rec:
                    extra.append(f"Asset: {rec['asset_path']}")
                if "rights_status" in rec:
                    extra.append(f"Rights: {rec['rights_status']}")
                if "demonstrated_findings" in rec:
                    extra.append(f"Demonstrated findings: {', '.join(rec['demonstrated_findings'])}")

                cits = _format_citations(rec.get("source_paper_ids", []), sources)
                evs = []
                for eid in rec.get("evidence_ids", []):
                    ev = evidence.get(eid)
                    if not ev:
                        continue
                    orig = ev.get("original_excerpt") or ev.get("paraphrase_en") or ""
                    if orig:
                        evs.append(f"[{eid}] \"{orig}\"")

                doc_parts = [f"[{kind.upper()}] {label}"]
                if extra:
                    doc_parts.append(" | ".join(extra))
                if claims_text:
                    doc_parts.append("\n".join(claims_text))
                if evs:
                    doc_parts.append("Clinical Evidence:\n  • " + "\n  • ".join(evs[:4]))
                if cits:
                    doc_parts.append("Guideline Citations:\n  • " + "\n  • ".join(cits[:3]))

                meta = {
                    "kind": kind,
                    "label": label,
                    "source_paper_ids": rec.get("source_paper_ids", []),
                    "rights_status": rec.get("rights_status", ""),
                    "primary_citation": cits[0] if cits else "ISUOG Guidelines Archive",
                }
                chunks.append((rid, "\n".join(doc_parts), meta))

    # 2. Index all 1,445 standalone evidence excerpts (`evidence.jsonl`)
    ev_path = rdir / "records" / "evidence.jsonl"
    if ev_path.exists():
        with open(ev_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ev = json.loads(line)
                eid = ev.get("evidence_id", f"ev_{len(chunks)}")
                paraphrase = (ev.get("paraphrase_en") or "").strip()
                excerpt = (ev.get("original_excerpt") or "").strip()
                ev_type = ev.get("evidence_type") or "clinical_evidence"
                pid = ev.get("paper_id", "")
                cits = _format_citations([pid] if pid else [], sources)
                linked_labels = [id_to_summary[lid] for lid in ev.get("linked_record_ids", []) if lid in id_to_summary]

                doc_parts = [f"[EVIDENCE] {eid} ({ev_type})"]
                if paraphrase:
                    doc_parts.append(f"Clinical Summary: {paraphrase}")
                if excerpt:
                    doc_parts.append(f'Original Excerpt: "{excerpt}"')
                ctx = []
                if ev.get("gestational_age_context"):
                    ctx.append(f"GA: {ev['gestational_age_context']}")
                if ev.get("modality_context") or ev.get("modality"):
                    ctx.append(f"Modality: {ev.get('modality_context') or ev.get('modality')}")
                if ev.get("limitations"):
                    ctx.append(f"Limitations: {ev['limitations']}")
                if ctx:
                    doc_parts.append(" | ".join(ctx))
                if linked_labels:
                    doc_parts.append("Linked Records: " + "; ".join(linked_labels[:4]))
                if cits:
                    doc_parts.append(f"Guideline Citation: {cits[0]}")

                chunks.append((
                    eid,
                    "\n".join(doc_parts),
                    {
                        "kind": "evidence",
                        "label": f"{eid} · {(paraphrase or excerpt)[:80]}",
                        "source_paper_ids": [pid] if pid else [],
                        "rights_status": "",
                        "primary_citation": cits[0] if cits else (ev.get("doi") or "ISUOG Archive"),
                    },
                ))

    # 3. Index all 1,500 clinical relationships (`relationships.jsonl`) resolved to labels
    rel_path = rdir / "records" / "relationships.jsonl"
    if rel_path.exists():
        with open(rel_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rel = json.loads(line)
                rid = rel.get("id", f"rel_{len(chunks)}")
                subj_id = rel.get("subject_id", "")
                obj_id = rel.get("object_id", "")
                pred = rel.get("predicate", "related_to").replace("_", " ")
                subj = id_to_summary.get(subj_id, subj_id)
                obj = id_to_summary.get(obj_id, obj_id)
                cits = _format_citations(rel.get("source_paper_ids", []), sources)

                ev_texts = []
                for eid in rel.get("evidence_ids", []):
                    ev = evidence.get(eid)
                    if ev:
                        txt = ev.get("paraphrase_en") or ev.get("original_excerpt") or ""
                        if txt:
                            ev_texts.append(f"[{eid}] {txt}")

                label = f"{subj} -> {pred} -> {obj}"
                doc_parts = [f"[RELATIONSHIP] {label}"]
                if rel.get("derivation"):
                    doc_parts.append(f"Derivation: {rel['derivation']}")
                if ev_texts:
                    doc_parts.append("Supporting Evidence: " + " | ".join(ev_texts[:2]))
                if cits:
                    doc_parts.append(f"Source: {cits[0]}")

                chunks.append((
                    rid,
                    "\n".join(doc_parts),
                    {
                        "kind": "relationship",
                        "label": label[:120],
                        "source_paper_ids": rel.get("source_paper_ids", []),
                        "rights_status": "",
                        "primary_citation": cits[0] if cits else "ISUOG Knowledge Graph",
                    },
                ))

    # 4. Index all 68 primary clinical sources (`sources.jsonl`)
    src_path = rdir / "records" / "sources.jsonl"
    if src_path.exists():
        with open(src_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                s = json.loads(line)
                pid = s.get("paper_id", f"src_{len(chunks)}")
                title = s.get("title", "Clinical Source")
                year = s.get("year", "")
                authors = ", ".join(s.get("authors", []))
                journal = s.get("journal", "")
                doi = s.get("doi", "")
                pmid = s.get("pmid", "")
                text = (
                    f"[SOURCE] [{year}] {title}\n"
                    f"Authors: {authors}\n"
                    f"Journal: {journal} | DOI: {doi} | PMID: {pmid}"
                )
                chunks.append((
                    pid,
                    text,
                    {
                        "kind": "source",
                        "label": f"[{year}] {title}"[:120],
                        "source_paper_ids": [pid],
                        "rights_status": "",
                        "primary_citation": f"{(s.get('authors') or ['Unknown'])[0]} et al. ({year}), {journal}",
                    },
                ))

    # 5. Include rag-only/readme.md dataset overview
    readme_path = rdir / "readme.md"
    if readme_path.exists():
        readme_text = readme_path.read_text(encoding="utf-8").strip()
        if readme_text:
            chunks.append((
                "rag_only_readme",
                f"[DATASET_OVERVIEW] rag-only archive documentation\n{readme_text}",
                {
                    "kind": "documentation",
                    "label": "rag-only Dataset Overview & Provenance",
                    "source_paper_ids": [],
                    "rights_status": "",
                    "primary_citation": "WombCare rag-only Export Manifest",
                },
            ))

    return chunks


# ══════════════════════════════════════════════════════════════════════════
# RETRIEVAL ENGINE 1 – Direct SQLite FTS5 (Zero-dependency & instant)
# ══════════════════════════════════════════════════════════════════════════
def retrieve_sqlite_fts(query: str, k: int = TOP_K, data_dir: Path | str = RAG_DIR) -> list[str]:
    """
    Search `rag-only/indexes/kb.sqlite` using SQLite FTS5 full-text search with BM25.
    Works 100% offline with zero dependencies or API keys.
    """
    db_file = Path(data_dir) / "indexes" / "kb.sqlite"
    if not db_file.exists():
        return []

    sources, evidence = load_sources_and_evidence(data_dir)

    tokens = re.findall(r"[a-zA-Z0-9]+", query)
    if not tokens:
        return []

    stopwords = {
        "a", "an", "the", "and", "or", "in", "on", "of", "to", "for", "is", "are",
        "with", "at", "by", "from", "what", "how", "does", "scan", "ultrasound",
        "patient", "can", "you", "tell", "me", "show"
    }
    meaningful = [t for t in tokens if t.lower() not in stopwords] or tokens

    # FTS5 query with prefix wildcards for medical stem matching
    fts_expr = " OR ".join(f'"{t}"*' for t in meaningful[:8])

    try:
        conn = sqlite3.connect(str(db_file))
        cursor = conn.execute("""
            SELECT r.id, r.kind, r.label, f.content, bm25(records_fts) as rank
            FROM records_fts f
            JOIN records r ON r.id = f.id
            WHERE records_fts MATCH ?
            ORDER BY rank
            LIMIT ?
        """, (fts_expr, k))
        rows = cursor.fetchall()
    except Exception:
        # Fallback to simple phrase search
        try:
            safe_query = " OR ".join(f'"{t}"' for t in meaningful[:5])
            cursor = conn.execute("""
                SELECT r.id, r.kind, r.label, f.content, 0 as rank
                FROM records_fts f
                JOIN records r ON r.id = f.id
                WHERE records_fts MATCH ?
                LIMIT ?
            """, (safe_query, k))
            rows = cursor.fetchall()
        except Exception:
            return []
    finally:
        conn.close()

    chunks = []
    for rid, kind, label, content, rank in rows:
        # Fetch citations from sources
        cits = []
        try:
            conn_sub = sqlite3.connect(str(db_file))
            p_row = conn_sub.execute("SELECT source_paper_ids FROM records WHERE id = ?", (rid,)).fetchone()
            conn_sub.close()
            if p_row and p_row[0]:
                pids = json.loads(p_row[0])
                for pid in pids:
                    if pid in sources:
                        s = sources[pid]
                        first_author = s.get("authors", ["Unknown"])[0]
                        cits.append(f"{first_author} et al. ({s.get('year', '')}), \"{s.get('title', '')}\" [{s.get('journal', '')}]")
        except Exception:
            pass

        doc_parts = [f"[{kind.upper()}] {label}"]
        clean_content = content.strip()
        if clean_content.lower().startswith(label.lower()):
            clean_content = clean_content[len(label):].strip()
        if clean_content:
            doc_parts.append(clean_content)
        if cits:
            doc_parts.append("Guideline Citations:\n  • " + "\n  • ".join(cits[:2]))

        chunks.append("\n".join(doc_parts))

    return chunks


# ── Retrieval Engines: SQLite FTS5, FAISS (OpenAI), ChromaDB, OpenAI VS ───
def rebuild_sqlite_fts(data_dir: Path | str = RAG_DIR) -> int:
    """
    Rebuild `rag-only/indexes/kb.sqlite` across ALL files/chunks in `rag-only/`
    (views, diseases, findings, workflows, cases, media, evidence, relationships,
    sources, and readme.md). Returns total indexed rows.
    """
    rdir = Path(data_dir)
    db_file = rdir / "indexes" / "kb.sqlite"
    db_file.parent.mkdir(parents=True, exist_ok=True)
    chunks = load_clinical_chunks(rdir)

    conn = sqlite3.connect(str(db_file))
    try:
        conn.execute("DROP TABLE IF EXISTS records_fts")
        conn.execute("DROP TABLE IF EXISTS records")
        conn.execute(
            "CREATE TABLE records (id TEXT PRIMARY KEY, kind TEXT, label TEXT, source_paper_ids TEXT, rights_status TEXT)"
        )
        conn.execute(
            "CREATE VIRTUAL TABLE records_fts USING fts5(id UNINDEXED, label, content)"
        )

        seen_ids: set[str] = set()
        inserted = 0
        for rid, text, meta in chunks:
            uid = rid if rid not in seen_ids else f"{rid}_{inserted}"
            seen_ids.add(uid)
            conn.execute(
                "INSERT INTO records (id, kind, label, source_paper_ids, rights_status) VALUES (?, ?, ?, ?, ?)",
                (
                    uid,
                    meta.get("kind", ""),
                    meta.get("label", ""),
                    json.dumps(meta.get("source_paper_ids", []), ensure_ascii=False),
                    meta.get("rights_status", ""),
                ),
            )
            conn.execute(
                "INSERT INTO records_fts (id, label, content) VALUES (?, ?, ?)",
                (uid, meta.get("label", ""), text),
            )
            inserted += 1
        conn.commit()
    finally:
        conn.close()

    print(f"[RAG-FTS5] Rebuilt {db_file} with {inserted} clinical records.", flush=True)
    return inserted


def _embed_texts_openai(texts: list[str]) -> np.ndarray:
    """Call OpenAI embeddings API (`text-embedding-3-small`) and return float32 L2-normalized vectors."""
    if not client:
        raise RuntimeError("OPENAI_API_KEY is not configured; cannot generate OpenAI embeddings.")
    safe_inputs = [t[:24000] if len(t) > 24000 else t for t in texts]
    resp = client.embeddings.create(model=EMBED_MODEL, input=safe_inputs)
    vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)
    return vecs


def build_faiss_vector_store(
    data_dir: Path | str = RAG_DIR,
    faiss_dir: Path | str = FAISS_DIR,
    force_reindex: bool = False,
) -> Path:
    """
    Build persistent FAISS vector index (`IndexFlatIP` on L2-normalized OpenAI
    `text-embedding-3-small` vectors) across ALL clinical files in `rag-only/`.
    """
    import faiss

    global _faiss_index_cache, _faiss_chunks_cache

    fdir = Path(faiss_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    index_path = fdir / "rag.index"
    chunks_path = fdir / "chunks.jsonl"
    manifest_path = fdir / "manifest.json"

    if index_path.exists() and chunks_path.exists() and not force_reindex:
        existing_idx = faiss.read_index(str(index_path))
        if existing_idx.ntotal >= 4000:
            print(f"[RAG-FAISS] Index already built with {existing_idx.ntotal} vectors. Use --force to rebuild.", flush=True)
            return index_path

    chunks = load_clinical_chunks(data_dir)
    total = len(chunks)
    if total == 0:
        raise RuntimeError(f"No chunks found in {data_dir}")

    print(f"[RAG-FAISS] Embedding {total} clinical chunks via OpenAI `{EMBED_MODEL}`...", flush=True)
    batch_size = 100
    all_vecs: list[np.ndarray] = []
    for i in range(0, total, batch_size):
        batch_texts = [c[1] for c in chunks[i:i + batch_size]]
        vecs = _embed_texts_openai(batch_texts)
        all_vecs.append(vecs)
        if (i // batch_size + 1) % 5 == 0 or (i + batch_size) >= total:
            print(f"  -> Embedded {min(i + batch_size, total)} / {total} chunks...", flush=True)

    matrix = np.vstack(all_vecs).astype(np.float32)
    faiss.normalize_L2(matrix)

    dim = int(matrix.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(matrix)
    faiss.write_index(index, str(index_path))

    kind_counts: dict[str, int] = {}
    with open(chunks_path, "w", encoding="utf-8") as cf:
        for idx, (cid, text, meta) in enumerate(chunks):
            kind = meta.get("kind", "record")
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
            cf.write(json.dumps({
                "idx": idx,
                "id": cid,
                "kind": kind,
                "label": meta.get("label", ""),
                "primary_citation": meta.get("primary_citation", ""),
                "text": text,
            }, ensure_ascii=False) + "\n")

    manifest = {
        "vector_db": "faiss",
        "index_type": "IndexFlatIP (cosine via L2 normalization)",
        "embed_model": EMBED_MODEL,
        "dimension": dim,
        "total_vectors": int(index.ntotal),
        "chunk_counts_by_kind": kind_counts,
        "source_dir": str(Path(data_dir).resolve()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with _faiss_lock:
        _faiss_index_cache = index
        _faiss_chunks_cache = None

    print(f"[RAG-FAISS] Built {index_path} ({index.ntotal} vectors, {dim}d).", flush=True)
    return index_path


def _load_faiss_store(faiss_dir: Path | str = FAISS_DIR):
    import faiss

    global _faiss_index_cache, _faiss_chunks_cache
    with _faiss_lock:
        fdir = Path(faiss_dir)
        idx_path = fdir / "rag.index"
        chunks_path = fdir / "chunks.jsonl"
        if not idx_path.exists() or not chunks_path.exists():
            return None, []
        if _faiss_index_cache is None or _faiss_chunks_cache is None:
            _faiss_index_cache = faiss.read_index(str(idx_path))
            loaded: list[dict] = []
            with open(chunks_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        loaded.append(json.loads(line))
            _faiss_chunks_cache = loaded
        return _faiss_index_cache, _faiss_chunks_cache


def retrieve_faiss(query: str, k: int = TOP_K, faiss_dir: Path | str = FAISS_DIR) -> list[str]:
    """Semantic search over FAISS vector index using OpenAI `text-embedding-3-small`."""
    if not client:
        return []
    try:
        import faiss

        index, chunk_rows = _load_faiss_store(faiss_dir)
        if index is None or not chunk_rows or index.ntotal == 0:
            return []

        q_vec = _embed_texts_openai([_expand_query(query)])
        faiss.normalize_L2(q_vec)
        top_n = min(max(k, 1), int(index.ntotal))
        _, indices = index.search(q_vec, top_n)
        results: list[str] = []
        for i in indices[0]:
            if 0 <= i < len(chunk_rows):
                txt = chunk_rows[i].get("text", "")
                if txt and txt not in results:
                    results.append(txt)
        return results
    except Exception as e:
        print(f"[RAG-FAISS] Retrieval fallback ({e})", flush=True)
        return []


def build_local_vector_store(data_dir: Path | str = RAG_DIR,
                             collection_name: str = CHROMA_COLLECTION,
                             force_reindex: bool = False) -> None:
    """Build primary local vector store (FAISS + OpenAI embeddings) and refresh FTS5."""
    rebuild_sqlite_fts(data_dir)
    build_faiss_vector_store(data_dir, force_reindex=force_reindex)


def _compute_image_descriptor(b64_jpeg: str) -> Optional[np.ndarray]:
    """
    Compute the 128-d visual descriptor (64-bin grayscale histogram + 64-bit 8x8
    perceptual hash, L2-normalized) matching `rag-only/indexes/image_vectors.npy`.
    """
    try:
        raw = base64.b64decode(b64_jpeg)
        img = Image.open(io.BytesIO(raw)).convert("L")
        gray = np.asarray(img, dtype=np.uint8)
        hist, _ = np.histogram(gray, bins=64, range=(0, 256))
        hist_f = hist.astype(np.float32)
        hist_f = hist_f / (float(hist_f.sum()) or 1.0)

        small = np.asarray(img.resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32)
        bits = (small > float(small.mean())).astype(np.float32).flatten()

        vec = np.concatenate([hist_f, bits]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec
    except Exception:
        return None


def _load_media_image_store(data_dir: Path | str = RAG_DIR):
    """Load precomputed 128-d visual vectors + `media.jsonl` metadata into a FAISS index."""
    import faiss

    global _img_faiss_index_cache, _img_meta_cache
    with _img_index_lock:
        if _img_faiss_index_cache is not None and _img_meta_cache is not None:
            return _img_faiss_index_cache, _img_meta_cache

        rdir = Path(data_dir)
        vecs_path = rdir / "indexes" / "image_vectors.npy"
        ids_path = rdir / "indexes" / "image_ids.json"
        media_path = rdir / "records" / "media.jsonl"
        if not (vecs_path.exists() and ids_path.exists() and media_path.exists()):
            return None, []

        arr = np.load(str(vecs_path)).astype(np.float32)
        faiss.normalize_L2(arr)
        ids = json.loads(ids_path.read_text(encoding="utf-8"))

        media_by_id: dict[str, dict] = {}
        with open(media_path, "r", encoding="utf-8") as mf:
            for line in mf:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    media_by_id[rec.get("id", "")] = rec

        sources, evidence = load_sources_and_evidence(rdir)
        meta_rows: list[dict[str, str]] = []
        for mid in ids:
            rec = media_by_id.get(mid, {})
            label = rec.get("label", mid)
            view = rec.get("view") or "unspecified view"
            caption = (rec.get("caption") or "").strip()
            anat = ", ".join(rec.get("anatomical_structures", []))
            findings = ", ".join(rec.get("demonstrated_findings", []))
            cits = _format_citations(rec.get("source_paper_ids", []), sources)
            ev_texts = []
            for eid in rec.get("evidence_ids", []):
                ev = evidence.get(eid)
                if ev:
                    t = ev.get("paraphrase_en") or ev.get("original_excerpt") or ""
                    if t:
                        ev_texts.append(f"[{eid}] {t}")

            parts = [f"[VISUAL IMAGE MATCH] {label} (ID: {mid}, View: {view})"]
            if anat:
                parts.append(f"Anatomical structures: {anat}")
            if findings:
                parts.append(f"Demonstrated findings: {findings}")
            if caption:
                parts.append(f"Reference Caption: {caption}")
            if ev_texts:
                parts.append("Evidence: " + " | ".join(ev_texts[:2]))
            if cits:
                parts.append(f"Citation: {cits[0]}")
            meta_rows.append({
                "id": mid,
                "view": str(view),
                "keywords": " ".join(p for p in (view, anat, findings) if p),
                "text": "\n".join(parts),
            })

        idx = faiss.IndexFlatIP(int(arr.shape[1]))
        idx.add(arr)
        _img_faiss_index_cache = idx
        _img_meta_cache = meta_rows
        return _img_faiss_index_cache, _img_meta_cache


def retrieve_by_image_frames(
    frames: list[Any],
    k: int = 2,
    data_dir: Path | str = RAG_DIR,
) -> tuple[list[str], list[str]]:
    """
    Search `rag-only/indexes/image_vectors.npy` via FAISS using uploaded ultrasound
    image frames directly. Returns `(matched_chunks, matched_keywords)`.
    """
    if not frames:
        return [], []
    try:
        idx, meta_rows = _load_media_image_store(data_dir)
        if idx is None or not meta_rows or idx.ntotal == 0:
            return [], []

        sample_step = max(1, len(frames) // 4)
        sample_frames = frames[::sample_step][:4]

        best_by_id: dict[str, tuple[float, dict[str, str]]] = {}
        for f in sample_frames:
            b64 = getattr(f, "b64", None)
            if not b64:
                continue
            q_vec = _compute_image_descriptor(b64)
            if q_vec is None:
                continue
            q_mat = np.expand_dims(q_vec, axis=0)
            scores, indices = idx.search(q_mat, min(max(k * 2, 4), int(idx.ntotal)))
            for score, r_idx in zip(scores[0], indices[0]):
                if 0 <= r_idx < len(meta_rows):
                    row = meta_rows[r_idx]
                    mid = row["id"]
                    prev = best_by_id.get(mid)
                    if prev is None or float(score) > prev[0]:
                        best_by_id[mid] = (float(score), row)

        ranked = sorted(best_by_id.values(), key=lambda item: item[0], reverse=True)[:k]
        chunks = [f"{item[1]['text']}\nVisual Similarity Score: {item[0]:.3f}" for item in ranked]
        keywords = [item[1]["keywords"] for item in ranked if item[1].get("keywords")]
        return chunks, keywords
    except Exception as e:
        print(f"[RAG-Image] Visual search fallback ({e})", flush=True)
        return [], []


def retrieve_chroma(query: str, k: int = TOP_K, collection_name: str = CHROMA_COLLECTION) -> list[str]:
    """Query ChromaDB semantic index."""
    import chromadb
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

    if OPENAI_API_KEY:
        os.environ["CHROMA_OPENAI_API_KEY"] = OPENAI_API_KEY

    chroma = chromadb.PersistentClient(path=CHROMA_DIR)
    ef = OpenAIEmbeddingFunction(
        api_key=OPENAI_API_KEY,
        api_key_env_var="OPENAI_API_KEY",
        model_name=EMBED_MODEL
    )
    try:
        coll = chroma.get_collection(collection_name, embedding_function=ef)
        if coll.count() == 0:
            return []
        res = coll.query(query_texts=[_expand_query(query)], n_results=k)
        return res["documents"][0] if res.get("documents") else []
    except Exception as e:
        return []


def retrieve_local(query: str, k: int = TOP_K) -> list[str]:
    """
    Hybrid local retrieval:
    Merges FAISS OpenAI semantic embeddings (`faiss_db/rag.index`) with SQLite FTS5
    exact clinical term matching (`rag-only/indexes/kb.sqlite`).
    """
    results: list[str] = []

    # 1. Try FAISS + OpenAI Embeddings (primary vector DB)
    faiss_chunks = retrieve_faiss(query, k=k)
    if not faiss_chunks:
        # Optional legacy fallback if FAISS index isn't built yet
        faiss_chunks = retrieve_chroma(query, k=k)
    for c in faiss_chunks:
        if c not in results:
            results.append(c)

    # 2. Augment / fallback with SQLite FTS5 keyword search
    fts_chunks = retrieve_sqlite_fts(query, k=k)
    for c in fts_chunks:
        if c not in results:
            results.append(c)

    return results[:k] if results else fts_chunks[:k]


# ══════════════════════════════════════════════════════════════════════════
# RETRIEVAL ENGINE 3 – OpenAI Vector Store (Production Cloud)
# ══════════════════════════════════════════════════════════════════════════
def build_openai_vector_store(data_dir: Path | str = RAG_DIR) -> str:
    """
    Compile `rag-only` into a structured clinical reference markdown guide,
    upload to OpenAI Files API, and create an OpenAI Vector Store.
    """
    if not client:
        raise ValueError("OPENAI_API_KEY not set.")

    kb_file = compile_rag_knowledge_base(data_dir)
    print(f"[RAG] Uploading compiled knowledge base {kb_file} to OpenAI Files API …")

    with open(kb_file, "rb") as fh:
        uploaded = client.files.create(file=fh, purpose="assistants")
    file_id = uploaded.id
    print(f"[RAG] File uploaded -> file_id={file_id}")

    vs_api = getattr(client, "vector_stores", getattr(client.beta, "vector_stores", None))
    vs = vs_api.create(name=VS_NAME)
    vs_id = vs.id
    print(f"[RAG] Vector store created -> vs_id={vs_id}")

    vs_api.files.create(vector_store_id=vs_id, file_id=file_id)
    print("[RAG] Waiting for OpenAI vector indexing …", end="", flush=True)
    while True:
        status = vs_api.files.list(vector_store_id=vs_id).data
        states = [f.status for f in status]
        if all(s == "completed" for s in states):
            break
        if any(s == "failed" for s in states):
            raise RuntimeError("OpenAI Vector store indexing failed.")
        print(".", end="", flush=True)
        time.sleep(2)

    print(f"\n[RAG] Indexing complete! Add to .env: {VS_ID_ENV}={vs_id}")
    return vs_id


def retrieve_openai(query: str,
                    vs_id: Optional[str] = None,
                    k: int = TOP_K) -> list[str]:
    """Query the OpenAI Vector Store."""
    if not client:
        return []

    vs_id = vs_id or os.environ.get(VS_ID_ENV, "").strip()
    if not vs_id:
        return []

    vs_api = getattr(client, "vector_stores", getattr(client.beta, "vector_stores", None))
    if vs_api and hasattr(vs_api, "search"):
        try:
            res = vs_api.search(vector_store_id=vs_id, query=_expand_query(query), max_num_results=k)
            chunks: list[str] = []
            for item in res.data:
                content = getattr(item, "content", None)
                if content:
                    if isinstance(content, list):
                        for c in content:
                            text = getattr(c, "text", str(c))
                            if text and text not in chunks:
                                chunks.append(text)
                    elif isinstance(content, str):
                        chunks.append(content)
            if chunks:
                return chunks[:k]
        except Exception as e:
            print(f"[RAG] vector_stores.search error: {e}")

    # Fallback to Assistants file_search
    return _retrieve_via_assistant(query, vs_id, k)


def _retrieve_via_assistant(query: str, vs_id: str, k: int) -> list[str]:
    """Fallback file_search via OpenAI Assistants."""
    if not client:
        return []
    asst = client.beta.assistants.create(
        name="_rag_retriever_tmp",
        model="gpt-4o-mini",
        instructions="Return the most relevant guideline excerpts verbatim.",
        tools=[{"type": "file_search"}],
        tool_resources={"file_search": {"vector_store_ids": [vs_id]}},
    )
    thread = client.beta.threads.create(
        messages=[{"role": "user", "content": _expand_query(query)}]
    )
    run = client.beta.threads.runs.create_and_poll(
        thread_id=thread.id,
        assistant_id=asst.id,
    )
    msgs = client.beta.threads.messages.list(thread_id=thread.id)
    chunks: list[str] = []
    for msg in msgs.data:
        if msg.role == "assistant":
            for block in msg.content:
                if block.type == "text":
                    for ann in getattr(block.text, "annotations", []):
                        if ann.type == "file_citation":
                            chunks.append(getattr(ann, "text", ""))
                    if not chunks:
                        chunks.append(block.text.value)
    client.beta.assistants.delete(asst.id)
    return chunks[:k]


def _expand_query(query: str) -> str:
    """Prepend clinical context for semantic retrieval across rag-only dataset."""
    return f"Clinical ultrasound sonography: {query.strip()}"


# ── Unified Public Interface ───────────────────────────────────────────────
def retrieve(query: str, k: int = TOP_K) -> list[str]:
    """
    Unified public retrieval entry point:
      • If OPENAI_VECTOR_STORE_ID is set in .env -> queries OpenAI Vector Store
      • Else -> queries local hybrid RAG (ChromaDB + SQLite FTS5) on `rag-only`
    """
    vs_id = os.environ.get(VS_ID_ENV, "").strip()
    if vs_id and client:
        try:
            chunks = retrieve_openai(query, vs_id=vs_id, k=k)
            if chunks:
                return chunks
        except Exception as e:
            print(f"[RAG] OpenAI vector store retrieval error: {e}. Falling back to local RAG.")

    return retrieve_local(query, k=k)


def format_rag_context(chunks: list[str]) -> str:
    """Format retrieved clinical records into a system prompt knowledge block."""
    if not chunks:
        return ""
    parts = [f"[Record {i+1}]\n{c.strip()}" for i, c in enumerate(chunks)]
    return (
        "============================================================\n"
        "RETRIEVED CLINICAL KNOWLEDGE BASE & GUIDELINE EVIDENCE (RAG):\n"
        "============================================================\n"
        "The following verified records are retrieved from the clinical knowledge base (`rag-only`).\n"
        "Ground diagnostic criteria, biometric ranges, anatomical checklist, and recommendations in these records.\n"
        "Cite supporting claims using in-text tags [Record 1], [Record 2], etc.\n\n"
        + "\n\n".join(parts)
    )


def extract_cited_excerpts(rag_chunks: list[str]) -> list[dict]:
    """Return structured citation metadata for UI rendering and API responses."""
    citations = []
    for i, c in enumerate(rag_chunks):
        lines = [line.strip() for line in c.strip().split("\n") if line.strip()]
        header = lines[0] if lines else f"Record [{i+1}]"
        citations.append({
            "id": i + 1,
            "label": f"Record [{i+1}] · {header[:60]}",
            "text": c.strip()[:600]
        })
    return citations


# ── CLI Helper ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"

    if cmd == "build-openai":
        target = sys.argv[2] if len(sys.argv) > 2 else str(RAG_DIR)
        vid = build_openai_vector_store(target)
        print(f"Done. Vector store ID = {vid}")

    elif cmd in ("build-faiss", "build-local"):
        target = sys.argv[2] if len(sys.argv) > 2 else str(RAG_DIR)
        rebuild_sqlite_fts(target)
        build_faiss_vector_store(target, force_reindex=True)

    elif cmd == "compile-kb":
        target = sys.argv[2] if len(sys.argv) > 2 else str(RAG_DIR)
        out = compile_rag_knowledge_base(target)
        print(f"Compiled KB created at: {out}")

    elif cmd == "query":
        q = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "four chamber view normal anatomy"
        chunks = retrieve(q)
        print(f"\nRetrieved {len(chunks)} chunks for query: '{q}'\n")
        for i, c in enumerate(chunks, 1):
            print(f"── Record {i} ──\n{c[:400]}\n")
    else:
        print("Usage:")
        print("  python pipeline2_rag.py build-faiss    [data_dir (default: rag-only)]")
        print("  python pipeline2_rag.py build-openai   [data_dir (default: rag-only)]")
        print("  python pipeline2_rag.py compile-kb     [data_dir (default: rag-only)]")
        print("  python pipeline2_rag.py query <question>")
