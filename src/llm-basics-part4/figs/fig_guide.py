"""Figures for the reading guide that opens 第五部分: the four stages and the five ways to shrink history."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)
out = lambda n: os.path.join(here, n + ".svg")

# ---------- the four stages ----------
stages = [
    ("一、做大，也做得起", "2023 年底—2024 年", "s1",
     ["稠密模型每个 token 都要", "用到全部参数，越大越贵"],
     ["MoE：每次只用一小部分", "MLA：历史压缩后再缓存", "FP8、把通信藏进计算"],
     ["DeepSeek V2、V3", "Qwen2.5"],
     ["推理靠模仿示范，", "示范贵，也限制上限"]),
    ("二、先想，再回答", "2025 年上半年", "s3",
     ["没有示范，推理能力", "能不能自己长出来"],
     ["只看答案对错的 RL，", "长思考自己出现；", "再蒸馏给小模型"],
     ["R1、Kimi k1.5", "Qwen3、MiniMax-M1"],
     ["思考动辄上万 token，", "却不会使用工具"]),
    ("三、动手做事", "2025 年下半年", "s2",
     ["几百次工具调用，", "历史越积越长"],
     ["合成工具和任务来训练；", "稀疏注意力少读历史，", "线性注意力压缩历史"],
     ["Kimi K2、GLM-4.5", "V3.2、MiniMax-M2"],
     ["历史存不下、读不动；", "可训练的环境不够用"]),
    ("四、长时间独立工作", "2026 年", "s1",
     ["上下文 1M，", "一个任务跑几小时"],
     ["历史先压缩，几层共用；", "分领域训练，再蒸馏合并；", "让模型自己造环境"],
     ["V4.1、K3、GLM-5.4", "Qwen4、MiniMax-M4"],
     ["评测跟不上，奖励被钻", "空子，攻防能力难收回"]),
]
W, cw, gap = 720, 168, 16
f = Fig(W, 392, "三年里的四个阶段：每个阶段的难题、突破、代表模型和留下的新问题")
rows = [("难题", 58, 62), ("突破", 128, 80), ("代表模型", 216, 60), ("留下的问题", 290, 62)]
for i, (name, when, k, hard, how, who, left) in enumerate(stages):
    x = i * (cw + gap)
    f.box(x, 2, cw, 46, name, k, sub=when, rx=8)
    for (lab, y, h), lines in zip(rows, (hard, how, who, left)):
        kind = "s2" if lab == "留下的问题" else "plain"
        f.box(x, y, cw, h, "", kind, rx=6)
        f.text(x + 10, y + 17, lab, "tick")
        for j, t in enumerate(lines):
            f.text(x + 10, y + 35 + j * 17, t, "lab2")
    if i < 3:
        # the problem left behind becomes the next stage's problem
        x2 = x + cw + gap
        f.raw(f'<path d="M{x+cw},{321} h{gap/2} V{89} h{gap/2-6}" style="fill:none;stroke:var(--muted);stroke-width:1.5" stroke-dasharray="5 4"/>')
        f.raw(f'<path d="M{x2},{89} l-8,-4 v8 Z" style="fill:var(--muted)"/>')
f.text(0, 378, "虚线：上一阶段留下的问题，成为下一阶段的难题。时间按代表模型的发布月份划分，相邻阶段有重叠。", "tick")
f.save(out("guide-stages"))

# ---------- five ways to shrink history ----------
f = Fig(720, 372, "少存、少读历史的五种办法：横向是历史 token，纵向是层，每一格是一条 KV")
CW, CH, NX, NY = 22, 14, 8, 4
panels = [
    ("原样保存", "每个 token、每一层各留一条", "全注意力（MHA）", "base"),
    ("① 每条存小一点", "共用几组 K、V，或压成短向量", "GQA、MLA、FP4 存储", "small"),
    ("② 几个 token 并成一条", "条目变少，细节也变粗", "CSA、HCA", "merge"),
    ("③ 几层共用一份", "只有少数层真正存 KV", "CSA2", "share"),
    ("④ 每次只读几条", "全部留着，按打分挑着读", "NSA、DSA、QSA、MSA", "pick"),
    ("⑤ 压成固定大小的状态", "历史再长，状态也不变大", "lightning、GDN、KDA", "state"),
]
S1 = "fill:var(--s1);fill-opacity:.75"
DIM = "fill:var(--s1);fill-opacity:.16"
for i, (name, what, who, k) in enumerate(panels):
    ox, oy = 14 + (i % 3) * 242, 34 + (i // 3) * 182
    f.text(ox, oy - 14, name, "lab")
    gw, gh = NX * CW, NY * CH
    f.raw(f'<rect x="{ox}" y="{oy}" width="{gw}" height="{gh}" rx="4" style="fill:var(--bg-soft);stroke:var(--line);stroke-width:1"/>')
    for r in range(NY):
        for c in range(NX):
            x, y = ox + c * CW, oy + r * CH
            if k == "base":
                f.raw(f'<rect x="{x+2}" y="{y+2}" width="{CW-4}" height="{CH-4}" rx="2" style="{S1}"/>')
            elif k == "small":
                f.raw(f'<rect x="{x+8}" y="{y+4}" width="{CW-16}" height="{CH-8}" rx="1.5" style="{S1}"/>')
            elif k == "merge" and c % 4 == 0:
                f.raw(f'<rect x="{x+36}" y="{y+2}" width="{CW-4}" height="{CH-4}" rx="2" style="{S1}"/>')
            elif k == "share":
                st = S1 if r == 0 else "fill:none;stroke:var(--s1);stroke-opacity:.35;stroke-width:1;stroke-dasharray:2 2"
                f.raw(f'<rect x="{x+2}" y="{y+2}" width="{CW-4}" height="{CH-4}" rx="2" style="{st}"/>')
            elif k == "pick":
                on = (r, c) in {(0, 1), (0, 6), (1, 3), (1, 6), (2, 0), (2, 6), (3, 4), (3, 7)}
                f.raw(f'<rect x="{x+2}" y="{y+2}" width="{CW-4}" height="{CH-4}" rx="2" style="{S1 if on else DIM}"/>')
        if k == "state":
            f.raw(f'<rect x="{ox+gw/2-14}" y="{oy+r*CH+2}" width="28" height="{CH-4}" rx="2" style="fill:var(--s3);fill-opacity:.8"/>')
    if i == 0:
        f.text(ox + gw + 6, oy + 12, "↓ 层", "tick")
        f.text(ox + gw + 6, oy + gh - 2, "→ 历史", "tick")
    f.text(ox, oy + gh + 20, what, "lab2")
    f.text(ox, oy + gh + 40, who, "lab2", weight=600)
    save = {"base": "", "share": "存得少，读取不变", "pick": "读得少，存储不变",
            "state": "存得少，读得也少，会丢细节"}.get(k, "存得少，读得也少")
    if save:
        f.text(ox, oy + gh + 60, save, "tick")
f.save(out("guide-history"))

# ---------- how much compute goes to post-training, relative to pre-training ----------
f = Fig(720, 214, "后训练的算力相当于预训练的百分之几：V3 0.2%，R1 5.5%，V3.2 超过 10%，MiniMax M4 21%")
rows = [("DeepSeek-V3", "2024.12", 0.19, "0.2%", "后训练合计"),
        ("DeepSeek-R1", "2025.01", 5.5, "5.5%", "含 R1-Zero，相对 V3 的预训练"),
        ("DeepSeek-V3.2", "2025.12", 10, "超过 10%", "后训练合计"),
        ("MiniMax M4", "2026.12", 21, "21%", "只算 RL")]
x0, x1, top, rh = 170, 560, 14, 40
X = lambda v: x0 + v / 25 * (x1 - x0)
for v in (0, 5, 10, 15, 20, 25):
    f.raw(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-6}" y2="{top+rh*4}"/>')
    f.text(X(v), top + rh * 4 + 18, f"{v}%", "tick", "middle")
for i, (n, d, v, lab, note) in enumerate(rows):
    y = top + i * rh
    f.text(x0 - 12, y + 15, n, "lab2", "end", weight=600)
    f.text(x0 - 12, y + 30, d, "tick", "end")
    f.raw(f'<rect class="s2f" x="{x0}" y="{y+8}" width="{max(X(v)-x0,2):.1f}" height="{rh-18}" rx="3"/>')
    if n.endswith("V3.2"):
        f.raw(f'<path d="M{X(v)+4:.1f},{y+rh/2-1} h14" style="stroke:var(--s2);stroke-width:2" stroke-dasharray="3 3"/>')
    dx = 24 if n.endswith("V3.2") else 8
    f.raw(f'<text class="lab2" x="{X(v)+dx:.1f}" y="{y+rh/2+4}"><tspan style="font-weight:600;fill:var(--text)">{lab}</tspan><tspan dx="8">{note}</tspan></text>')
f.raw(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{top-6}" y2="{top+rh*4}"/>')
f.save(out("guide-rlshare"))
