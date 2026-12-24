"""
Build the index

PDF -> extract and clean text -> split into sections by the PDF outline -> chunk each section -> embed -> store in Chroma

Usage
  python ingest.py                       # default: read data/iotwireless-dg.pdf, write chroma/ and data/chunks.jsonl
  python ingest.py --chunk-chars 1000 --overlap-chars 150
"""

import argparse
import json
import re
import time
import unicodedata

from pypdf import PdfReader

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION = "iotwireless"
# Skip the Amazon Sidewalk chapter (a different protocol, out of scope)
SKIP_TOP_LEVEL = {"AWS IoT Core for Amazon Sidewalk", "Table of Contents"}


# ---------------------------------------------------------------- 1. extract text

def clean_page(text):
    """Remove the page header (first line 'AWS IoT Wireless Developer Guide') and footer
    (last line '<section title> <page number>'), and turn ligatures such as ﬁ and ﬀ into plain letters."""
    text = unicodedata.normalize("NFKC", text)
    lines = text.split("\n")
    if lines and lines[0].strip() == "AWS IoT Wireless Developer Guide":
        lines = lines[1:]
    if lines and re.search(r"\s\d+$", lines[-1].strip()):
        lines = lines[:-1]
    return [l.rstrip() for l in lines]


def read_outline(reader):
    """Read the PDF's own outline: return [(depth, title, page)] in document order."""
    out = []

    def walk(items, depth):
        for x in items:
            if isinstance(x, list):
                walk(x, depth + 1)
            else:
                title = unicodedata.normalize("NFKC", x.title).strip()
                if title:
                    out.append((depth, title, reader.get_destination_page_number(x)))

    walk(reader.outline, 0)
    return out


# ---------------------------------------------------------------- 2. split into sections

def split_sections(pages, outline):
    """Use the line where each outline title appears in the text as a section boundary.
    If a title cannot be found in the text (rare), the section starts at the top of its page.
    Returns [{"path": [...], "page": n, "lines": [...]}]"""
    # flatten all lines, remembering their page
    flat = []
    for pno, lines in enumerate(pages):
        for l in lines:
            flat.append((pno, l))
    page_start = {}
    for i, (pno, _) in enumerate(flat):
        page_start.setdefault(pno, i)

    # find the start line of each heading
    starts = []
    cursor = 0
    for depth, title, pno in outline:
        begin = max(cursor, page_start.get(pno, cursor))
        pos = None
        for i in range(begin, min(len(flat), begin + 400)):   # search nearby only
            if flat[i][1].strip() == title:
                pos = i
                break
        if pos is None:
            pos = begin
        starts.append((pos, depth, title))
        cursor = pos

    sections = []
    path = []
    for k, (pos, depth, title) in enumerate(starts):
        path = path[:depth] + [title]
        end = starts[k + 1][0] if k + 1 < len(starts) else len(flat)
        body = [l for _, l in flat[pos + 1:end] if l.strip()]   # drop the heading line itself
        if not body:
            continue
        sections.append({"path": list(path), "page": flat[pos][0] + 1, "lines": body})
    return sections


# ---------------------------------------------------------------- 3. chunk within sections

def join_lines(lines):
    """PDF lines break mid-sentence; join them back into paragraphs. Start a new line only after
    a period or colon, or when the next line is a list item."""
    text = ""
    for l in lines:
        s = l.strip()
        if not text:
            text = s
        elif s.startswith(("•", "-")) or re.match(r"^\d+\.\s", s) or text.endswith((".", ":", "?")):
            text += "\n" + s
        else:
            text += " " + s
    return text


def chunk_text(text, max_chars, overlap_chars):
    """Accumulate paragraphs up to max_chars; split overlong paragraphs by sentence.
    Adjacent chunks keep a small overlap."""
    paras = [p for p in text.split("\n") if p.strip()]
    pieces = []
    for p in paras:
        if len(p) <= max_chars:
            pieces.append(p)
        else:
            sents = []
            for s in re.split(r"(?<=[.!?])\s+", p):
                # hard-split long content without periods (code, JSON) at word boundaries
                while len(s) > max_chars:
                    cut = s.rfind(" ", 0, max_chars)
                    cut = cut if cut > max_chars // 2 else max_chars
                    sents.append(s[:cut])
                    s = s[cut:].lstrip()
                sents.append(s)
            buf = ""
            for s in sents:
                if buf and len(buf) + len(s) + 1 > max_chars:
                    pieces.append(buf)
                    buf = s
                else:
                    buf = (buf + " " + s).strip()
            if buf:
                pieces.append(buf)

    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + len(p) + 1 > max_chars:
            chunks.append(cur)
            tail = cur[-overlap_chars:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail   # start at a whole word
            cur = tail + "\n" + p
        else:
            cur = (cur + "\n" + p).strip()
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="data/iotwireless-dg.pdf")
    ap.add_argument("--db", default="chroma")
    ap.add_argument("--chunks-out", default="data/chunks.jsonl")
    ap.add_argument("--chunk-chars", type=int, default=1000, help="maximum characters per chunk (about 250 tokens)")
    ap.add_argument("--overlap-chars", type=int, default=150)
    ap.add_argument("--min-chars", type=int, default=80, help="drop chunks shorter than this")
    args = ap.parse_args()

    t0 = time.time()
    reader = PdfReader(args.pdf)
    pages = [clean_page(p.extract_text() or "") for p in reader.pages]
    outline = read_outline(reader)
    sections = split_sections(pages, outline)
    sections = [s for s in sections if s["path"][0] not in SKIP_TOP_LEVEL]
    print(f"{len(reader.pages)} pages, {len(outline)} outline entries, "
          f"{len(sections)} sections ({time.time() - t0:.1f}s)")

    records = []
    for s in sections:
        breadcrumb = " > ".join(s["path"])
        for i, c in enumerate(chunk_text(join_lines(s["lines"]), args.chunk_chars, args.overlap_chars)):
            if len(c) < args.min_chars:
                continue
            records.append({
                "id": f"p{s['page']:03d}-{len(records):04d}",
                # The breadcrumb goes into the embedded text so headings help retrieval
                "text": f"Section: {breadcrumb}\n\n{c}",
                "section": breadcrumb,
                "page": s["page"],
            })
    sizes = sorted(len(r["text"]) for r in records)
    print(f"{len(records)} chunks, median {sizes[len(sizes) // 2]} chars, max {sizes[-1]}")

    with open(args.chunks_out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # embedding
    from fastembed import TextEmbedding
    t1 = time.time()
    model = TextEmbedding(EMBED_MODEL)
    vectors = [v.tolist() for v in model.passage_embed([r["text"] for r in records], batch_size=32)]
    print(f"Embeddings: {len(vectors)} x {len(vectors[0])} dims, {time.time() - t1:.1f}s")

    # write to Chroma (rebuilt on every run)
    import chromadb
    client = chromadb.PersistentClient(path=args.db)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine",
                                                         "embed_model": EMBED_MODEL})
    for i in range(0, len(records), 500):
        batch = records[i:i + 500]
        col.add(ids=[r["id"] for r in batch], documents=[r["text"] for r in batch],
                embeddings=vectors[i:i + 500],
                metadatas=[{"section": r["section"], "page": r["page"]} for r in batch])
    print(f"Stored in Chroma at {args.db}/ ({col.count()} chunks), total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
