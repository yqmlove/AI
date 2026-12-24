# Generates docs/architecture.svg (English) and docs/architecture.zh-CN.svg (Chinese)
# Usage: python docs/make_architecture.py en docs/architecture.svg
#              python docs/make_architecture.py zh docs/architecture.zh-CN.svg
import sys
lang = sys.argv[1]; out = sys.argv[2]
T = {
 "en": dict(off="Offline indexing: ingest.py", on="Online question answering: rag.py",
   pdf=["AWS IoT Wireless","Developer Guide (PDF)"], sec=["Split by PDF outline","into 454 sections"],
   ch=["789 chunks of ~1,000 chars","+ section breadcrumb"], emb=["bge-small-en-v1.5","embeddings"],
   q=["Question"], d=["Vector search","top 20"], b=["BM25","top 20"], f=["Reciprocal Rank","Fusion"],
   r=["Cross-encoder rerank","top 10 → top 3"], p=["Prompt v2"], g=["Gateway :8080","→ vLLM :8000","Qwen3.5-0.8B"]),
 "zh": dict(off="离线建索引：ingest.py", on="在线问答：rag.py",
   pdf=["AWS IoT Wireless","开发者指南 (PDF)"], sec=["按 PDF 目录","切成 454 个章节"],
   ch=["789 块，每块约 1,000 字符","+ 章节路径"], emb=["bge-small-en-v1.5","embedding"],
   q=["问题"], d=["向量检索","前 20"], b=["BM25","前 20"], f=["RRF 合并排名"],
   r=["cross-encoder 重排序","前 10 → 前 3"], p=["Prompt v2"], g=["网关 :8080","→ vLLM :8000","Qwen3.5-0.8B"]),
}[lang]
FONT = "font-family=\"'trebuchet ms', verdana, arial, 'PingFang SC', 'Microsoft YaHei', sans-serif\""
els = []
def text(x, y, lines, size=14, anchor="middle", weight="normal"):
    lh = size * 1.45; y0 = y - (len(lines) - 1) * lh / 2
    for i, l in enumerate(lines):
        els.append(f'<text x="{x}" y="{y0 + i*lh:.1f}" font-size="{size}" text-anchor="{anchor}" '
                   f'dominant-baseline="central" font-weight="{weight}" fill="#333" {FONT}>{l}</text>')
def box(cx, cy, w, h, lines):
    els.append(f'<rect x="{cx-w/2}" y="{cy-h/2}" width="{w}" height="{h}" rx="3" fill="#ECECFF" stroke="#9370DB" stroke-width="1"/>')
    text(cx, cy, lines); return (cx, cy, w, h)
def cylinder(cx, cy, w, h, label):
    ry = 8; x0 = cx - w/2; y0 = cy - h/2
    els.append(f'<path d="M{x0},{y0+ry} a{w/2},{ry} 0 0,0 {w},0 a{w/2},{ry} 0 0,0 {-w},0 l0,{h-2*ry} '
               f'a{w/2},{ry} 0 0,0 {w},0 l0,{-(h-2*ry)}" fill="#ECECFF" stroke="#9370DB" stroke-width="1"/>')
    text(cx, cy + 4, [label]); return (cx, cy, w, h)
def cluster(x, y, w, h, label):
    els.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#ffffde" stroke="#aaaa33" stroke-width="1"/>')
    text(x + w/2, y + 16, [label], size=14)
def arrow(points):
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
    els.append(f'<path d="{d}" fill="none" stroke="#333" stroke-width="1.5" marker-end="url(#arr)"/>')
R = lambda b: (b[0] + b[2]/2, b[1]); L = lambda b: (b[0] - b[2]/2, b[1])
TOP = lambda b: (b[0], b[1] - b[3]/2); BOT = lambda b: (b[0], b[1] + b[3]/2)

W = 1300
# top row: offline indexing
cluster(20, 10, W - 40, 130, T["off"])
y1 = 82; bw, bh = 200, 64
xs = [170, 440, 720, 1000]
pdf = box(xs[0], y1, bw, bh, T["pdf"]); sec = box(xs[1], y1, bw, bh, T["sec"])
ch = box(xs[2], y1, 230, bh, T["ch"]); emb = box(xs[3], y1, bw, bh, T["emb"])
arrow([R(pdf), L(sec)]); arrow([R(sec), L(ch)]); arrow([R(ch), L(emb)])

# middle: Chroma, directly above vector search
y3 = 400; xd = 300
db = cylinder(xd, 200, 110, 62, "Chroma")
# embedding -> Chroma: down, then left (elbow line)
arrow([BOT(emb), (emb[0], 200), (xd + 55, 200)])

# bottom row: online question answering
cluster(20, 260, W - 40, 250, T["on"])
q = box(110, y3, 120, 50, T["q"])
d = box(xd, y3 - 62, 160, 56, T["d"]); b = box(xd, y3 + 62, 160, 56, T["b"])
f = box(520, y3, 170, 56, T["f"]); r = box(760, y3, 210, 56, T["r"])
p = box(980, y3, 130, 50, T["p"]); g = box(1170, y3, 170, 78, T["g"])
arrow([BOT(db), TOP(d)])
arrow([R(q), (190, y3), (190, d[1]), L(d)]); arrow([R(q), (190, y3), (190, b[1]), L(b)])
arrow([R(d), (410, d[1]), (410, y3 - 10), (L(f)[0], y3 - 10)]); arrow([R(b), (410, b[1]), (410, y3 + 10), (L(f)[0], y3 + 10)])
arrow([R(f), L(r)]); arrow([R(r), L(p)]); arrow([R(p), L(g)])

H = 525
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       '<path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker></defs>'
       f'<rect width="{W}" height="{H}" fill="white"/>' + "".join(els) + "</svg>")
open(out, "w").write(svg)
