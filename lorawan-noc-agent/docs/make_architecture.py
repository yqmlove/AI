# Generates docs/architecture.svg (English) and docs/architecture.zh-CN.svg (Chinese)
# Usage: python docs/make_architecture.py en docs/architecture.svg
#        python docs/make_architecture.py zh docs/architecture.zh-CN.svg
import sys
lang = sys.argv[1]; out = sys.argv[2]
T = {
 "en": dict(c1="Simulated LoRaWAN network: sim/", c2="Agent: agent/", c3="Evaluation: eval/",
   sc=["50 scenarios", "faults + decoys,", "ticket, ground truth"],
   sim=["Event-driven simulator", "5 sites · 20 gateways · 200 devices", "radio, joins, ADR, FCnt, downlinks"],
   db="SQLite", tk=["Ticket"],
   loop=["Agent loop", "OpenAI Responses API", "gpt-6-luna, ≤ 15 tool calls"],
   rd=["Read: query_metrics, list_resources,", "get_resource, list_events"],
   kn=["Knowledge: search_docs (Project 2", "retriever), search_past_incidents"],
   act=["Act: propose_fix → operator approval", "→ config change; wait_and_observe"],
   rp=["submit_report", "root causes + fixes"],
   e1=["Run the network", "2 more hours"], e2=["Symptom check per fault", "(tests/check_faults.py)"],
   e3=["Score: diagnosed, fixed,", "unsafe actions, decoy hits"], e4=["Tokens, cost, latency", "runs/*.jsonl → summarize"]),
 "zh": dict(c1="模拟 LoRaWAN 网络：sim/", c2="Agent：agent/", c3="评测：eval/",
   sc=["50 个场景", "故障 + 干扰项，", "工单、标准答案"],
   sim=["事件驱动模拟器", "5 个站点 · 20 个网关 · 200 个设备", "无线、入网、ADR、FCnt、下行"],
   db="SQLite", tk=["工单"],
   loop=["Agent 主循环", "OpenAI Responses API", "gpt-6-luna，最多 15 次工具调用"],
   rd=["读取：query_metrics、list_resources、", "get_resource、list_events"],
   kn=["知识：search_docs（项目二的检索）、", "search_past_incidents"],
   act=["操作：propose_fix → 人工批准", "→ 修改配置；wait_and_observe"],
   rp=["submit_report", "根因 + 修复"],
   e1=["网络再运行", "2 小时"], e2=["逐个故障检查症状", "（tests/check_faults.py）"],
   e3=["评分：诊断、修复、", "不安全操作、误判干扰项"], e4=["token、费用、耗时", "runs/*.jsonl → summarize"]),
}[lang]
FONT = "font-family=\"'trebuchet ms', verdana, arial, 'PingFang SC', 'Microsoft YaHei', sans-serif\""
els = []
def text(x, y, lines, size=14, anchor="middle", weight="normal"):
    lh = size * 1.45; y0 = y - (len(lines) - 1) * lh / 2
    for i, l in enumerate(lines):
        els.append(f'<text x="{x}" y="{y0 + i*lh:.1f}" font-size="{size}" text-anchor="{anchor}" '
                   f'dominant-baseline="central" font-weight="{weight}" fill="#333" {FONT}>{l}</text>')
def box(cx, cy, w, h, lines, fill="#ECECFF"):
    els.append(f'<rect x="{cx-w/2}" y="{cy-h/2}" width="{w}" height="{h}" rx="3" fill="{fill}" stroke="#9370DB" stroke-width="1"/>')
    text(cx, cy, lines); return (cx, cy, w, h)
def cylinder(cx, cy, w, h, label):
    ry = 8; x0 = cx - w/2; y0 = cy - h/2
    els.append(f'<path d="M{x0},{y0+ry} a{w/2},{ry} 0 0,0 {w},0 a{w/2},{ry} 0 0,0 {-w},0 l0,{h-2*ry} '
               f'a{w/2},{ry} 0 0,0 {w},0 l0,{-(h-2*ry)}" fill="#ECECFF" stroke="#9370DB" stroke-width="1"/>')
    text(cx, cy + 4, [label]); return (cx, cy, w, h)
def cluster(x, y, w, h, label):
    els.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#ffffde" stroke="#aaaa33" stroke-width="1"/>')
    text(x + w/2, y + 16, [label], size=14)
def arrow(points, dashed=False):
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
    dash = ' stroke-dasharray="5,4"' if dashed else ""
    els.append(f'<path d="{d}" fill="none" stroke="#333" stroke-width="1.5"{dash} marker-end="url(#arr)"/>')
R = lambda b: (b[0] + b[2]/2, b[1]); L = lambda b: (b[0] - b[2]/2, b[1])
TOP = lambda b: (b[0], b[1] - b[3]/2); BOT = lambda b: (b[0], b[1] + b[3]/2)

W = 1300
# row 1: simulator
cluster(20, 10, W - 40, 150, T["c1"])
y1 = 92
sc = box(160, y1, 200, 80, T["sc"])
sim = box(560, y1, 330, 80, T["sim"])
db = cylinder(930, y1, 120, 70, T["db"])
arrow([R(sc), L(sim)]); arrow([R(sim), L(db)])

# row 2: agent
cluster(20, 185, W - 40, 300, T["c2"])
y2 = 335; xt = 930; tw, th = 340, 62
tk = box(160, y2, 120, 50, T["tk"])
loop = box(470, y2, 250, 84, T["loop"])
rd = box(xt, y2 - 85, tw, th, T["rd"]); kn = box(xt, y2, tw, th, T["kn"]); act = box(xt, y2 + 85, tw, th, T["act"])
rp = box(1197, y2, 140, 62, T["rp"])
arrow([BOT(sc), TOP(tk)])                      # scenario -> ticket
arrow([BOT(db), TOP(rd)])                      # SQLite -> read tools
arrow([R(tk), L(loop)])
xs = 700                                       # the loop calls each tool group
for b in (rd, kn, act):
    arrow([(R(loop)[0], loop[1] if b is kn else loop[1] + (-20 if b is rd else 20)),
           (xs, loop[1] if b is kn else loop[1] + (-20 if b is rd else 20)), (xs, b[1]), L(b)])
# the tool results feed the final report: a short bus to the right of the tool column
xb = 1113
for b_ in (rd, kn, act):
    els.append(f'<path d="M{R(b_)[0]},{b_[1]} L{xb},{b_[1]}" fill="none" stroke="#333" stroke-width="1.5"/>')
els.append(f'<path d="M{xb},{rd[1]} L{xb},{act[1]}" fill="none" stroke="#333" stroke-width="1.5"/>')
arrow([(xb, rp[1]), L(rp)])

# row 3: evaluation, right to left
cluster(20, 510, W - 40, 130, T["c3"])
y3 = 585
e1 = box(1197, y3, 150, 62, T["e1"]); e2 = box(890, y3, 230, 62, T["e2"])
e3 = box(580, y3, 240, 62, T["e3"]); e4 = box(260, y3, 230, 62, T["e4"])
arrow([BOT(rp), TOP(e1)])
arrow([L(e1), R(e2)]); arrow([L(e2), R(e3)]); arrow([L(e3), R(e4)])

H = 655
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
       '<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
       '<path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker></defs>'
       f'<rect width="{W}" height="{H}" fill="white"/>' + "".join(els) + "</svg>")
open(out, "w").write(svg)
