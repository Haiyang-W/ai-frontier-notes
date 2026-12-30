"""Figures added in the second pass over Part 4: roadmaps, ablation charts and mechanism sketches."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)
out = lambda n: os.path.join(here, n + ".svg")


def hbars(name, label, rows, xmin, xmax, ticks, note, fmt="{:g}", lw=210, W=720, tfmt="{:g}"):
    """Horizontal bar chart. rows: (label, value, cls)."""
    top, rh = 16, 34
    h = top + rh * len(rows) + (54 if note else 26)
    f = Fig(W, h, label)
    x0, x1 = lw, W - 60
    X = lambda v: x0 + (v - xmin) / (xmax - xmin) * (x1 - x0)
    yb = top + rh * len(rows)
    for t in ticks:
        f.raw(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top-4}" y2="{yb}"/>')
        f.text(X(t), yb + 16, tfmt.format(t), "tick", "middle")
    for i, (lab, v, c) in enumerate(rows):
        y = top + i * rh
        f.text(x0 - 10, y + rh / 2 + 4, lab, "lab2", "end")
        f.raw(f'<rect class="{c}f" x="{x0}" y="{y+7}" width="{X(v)-x0:.1f}" height="{rh-14}" rx="3"/>')
        f.text(X(v) + 6, y + rh / 2 + 4, fmt.format(v), "lab2")
    f.raw(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{top-4}" y2="{yb}"/>')
    if note:
        f.text(20, h - 12, note, "lab2")
    f.save(out(name))


def roadmap(name, label, gens, skip=()):
    """Problem chain of one lab. gens: (version, date, size, problem, approach, what it left open).
    skip: row indices without a dashed link to the next row, where the two are not cause and effect."""
    P = 80  # row pitch
    f = Fig(720, 24 + P * len(gens), label)
    f.text(203, 20, "要解决的问题", "lab", "middle")
    f.text(406, 20, "关键做法", "lab", "middle")
    f.text(615, 20, "随后显现的问题", "lab", "middle")
    for i, (n, d, z, p, m, l) in enumerate(gens):
        y = 36 + i * P
        f.text(2, y + 11, n, "lab2", weight=600)
        f.text(2, y + 28, d, "tick")
        f.text(2, y + 44, z, "tick")
        for x, w, s, style in ((116, 174, p, "soft"), (314, 184, m, "s1"), (522, 186, l, "s2")):
            if isinstance(s, tuple):
                f.box(x, y, w, 48, s[0], style, cls="lab2", rx=6, sub=s[1])
            else:
                f.box(x, y, w, 48, s, style, cls="lab2", rx=6)
        f.arrow(290, y + 24, 314, y + 24)
        f.arrow(498, y + 24, 522, y + 24)
        if i < len(gens) - 1 and i not in skip:
            f.arrow(615, y + 48, 203, y + P, dash=True)
    f.save(out(name))


# ---------- ch27: DeepSeek main line ----------
roadmap("ds-roadmap", "DeepSeek 主干模型的问题链：每一代解决上一代留下的瓶颈", [
    ("DeepSeek LLM", "2024.01", "67B 稠密", ("大模型只能训练一次", "超参数怎样定"), ("小模型上拟合 scaling law", "再外推到 67B"), ("每个 token 经过全部参数", "KV cache 近 390 KB")),
    ("V2", "2024.05", "236B-A21B", ("每个 token 的", "计算量与 KV cache"), ("MoE 减少计算", "MLA 压缩 KV cache"), ("辅助损失干扰训练", "跨卡通信随规模增加")),
    ("V3", "2024.12", "671B-A37B", "负载均衡与跨机通信", ("偏置均衡、FP8", "通信与计算重叠"), "推理能力依赖示范"),
    ("R1", "2025.01", "同 V3", ("没有示范", "怎样学会推理"), ("只按答案对错给奖励", "大规模强化学习"), ("不会使用工具", "思维链太长")),
    ("V3.1、V3.2", "2025.08–12", "同 V3", ("思考与工具分离", "长序列的注意力计算"), ("DSA 每次只读一小部分", "边思考边调用工具"), "KV cache 没有减少"),
    ("V4", "2026.04", "1.6T-A49B", ("1M 上下文的 KV 存储", "与 indexer 扫描"), ("CSA 压缩后再选择", "HCA 只压缩，全部读取"), ("Agent 反复读入长历史", "prefill 与 KV 传输成为瓶颈")),
    ("V4.1-Flash", "2026.09", "552B-A16B", ("prefill 的计算量", "KV cache 的存储与传输"), ("CED：prefill 计算约减半", "CSA2：多层共用一份 KV"), "多处近似叠加后的可靠性"),
])

# ---------- Kimi ----------

# KDA vs GDN forgetting
f = Fig(720, 250, "Gated DeltaNet 与 KDA 的遗忘方式")
def state(x, y, title, sub, shades):
    f.text(x + 110, y - 10, title, "lab", "middle")
    for r in range(6):
        for c in range(6):
            op = shades[r]
            f.raw(f'<rect x="{x + c*36}" y="{y + r*22}" width="34" height="20" rx="2" class="s1f" style="opacity:{op}"/>')
    f.text(x + 110, y + 150, sub, "lab2", "middle")
state(40, 40, "Gated DeltaNet：每个头一个遗忘系数", "整块状态按同一个比例衰减", [0.45] * 6)
state(420, 40, "KDA：每个维度一个遗忘系数", "有的维度长记，有的维度快忘", [0.9, 0.25, 0.6, 0.15, 0.75, 0.4])
f.text(20, 238, "状态 S 的每一行对应 key 的一个维度，颜色越深，保留的比例越高。KDA 把标量 α 换成对角矩阵 Diag(α)。", "lab2")
f.save(out("kimi-kda"))

hbars("kimi-ratio", "Kimi Linear 的混合比例消融",
      [("全 MLA（0:1）", 5.77, "s2"), ("1:1", 5.66, "s1"), ("3:1（采用）", 5.65, "s3"),
       ("7:1", 5.70, "s1"), ("15:1", 5.82, "s1")],
      5.5, 5.9, [5.5, 5.6, 5.7, 5.8, 5.9],
      "KDA 层 : MLA 层，激活参数约 0.65B 的小模型，验证集困惑度（越低越好）。3:1 与 1:1 几乎相同，推理更便宜。", fmt="{:.2f}", lw=170, tfmt="{:.1f}")

f = Fig(720, 236, "标准残差与块级 AttnRes")
f.text(170, 22, "标准残差：逐层相加", "lab", "middle")
for i in range(5):
    f.box(90, 34 + i * 36, 160, 26, f"第 {i+1} 层输出", "soft", cls="lab2", rx=5)
    if i: f.arrow(170, 34 + i * 36 - 10, 170, 34 + i * 36)
f.text(530, 22, "AttnRes：按权重读取之前各块", "lab", "middle")
for i in range(4):
    f.box(400 + 0, 34 + i * 36, 130, 26, f"块 {i+1} 的输出和", "s3", cls="lab2", rx=5)
f.box(580, 88, 120, 50, "当前层的输入", "s1", cls="lab2", rx=6, sub="softmax 加权")
for i in range(4):
    f.arrow(530, 47 + i * 36, 580, 113)
f.text(20, 224, "K3：93 层分成 8 块，每层用一个可学习的查询向量对各块输出做注意力，只需保存各块和嵌入层的输出，而不是全部 93 层的输出。", "lab2")
f.save(out("kimi-attnres"))

# ---------- GLM ----------

# Muon on MLA's up-projection: the matrix stacks all heads. Orthogonalised as a whole, the heads share one
# scale and split a fixed total; split by head, each gets the same share. Bar lengths are illustrative.
f = Fig(720, 254, "Muon 更新 MLA up-projection 矩阵的两种方式：整个矩阵一起正交化，按头拆分后分别正交化")
for x, title, gap, ws, note in (
        (8, "整个矩阵一起正交化", 0, (118, 22, 40, 14, 84, 22), "梯度大的头主导更新方向，其余的头更新不足"),
        (380, "按头拆分后分别正交化（Muon Split）", 5, (50,) * 6, "每个头的更新幅度相同，互不影响")):
    f.text(x, 18, title, "lab")
    f.text(x + 45, 42, "up-projection", "tick", "middle")
    f.text(x + 112, 42, "这一步的更新幅度（示意）", "tick")
    for i, w in enumerate(ws):
        y = 52 + i * (26 + gap)
        f.raw(f'<rect x="{x}" y="{y}" width="90" height="26" rx="{4 if gap else 0}" style="fill:var(--s1);fill-opacity:.12;stroke:var(--s1);stroke-width:1.2"/>')
        f.text(x + 45, y + 17, "……" if i == 4 else f"头 {'n' if i == 5 else i + 1}", "lab2", "middle")
        f.raw(f'<rect x="{x+112}" y="{y+6}" width="{w}" height="14" rx="3" class="{"s2f" if w > 80 else "s1f"}"/>')
    f.text(x, 52 + 6 * 26 + 5 * gap + 22, note, "lab2")
f.save(out("glm-muonsplit"))

# change of RULER 128K relative to each model's own full-attention baseline (GLM-5 report, Tables 5 and 6)
f = Fig(720, 206, "换用高效注意力后 RULER 128K 成绩相对全注意力基线的变化")
ax = f.axes(230, 640, 10, 174, (-35, 0), (0, 5))
ax.grid(xticks=[-30, -20, -10, 0], xfmt=lambda v: f"{v:g}".replace("-", "−"))
for i, (n, v, k) in enumerate([("滑动窗口，隔层替换", -30.35, "s2"), ("Gated DeltaNet 线性注意力", -11.28, "s2"),
                               ("SimpleGDN 线性注意力", -8.25, "s2"), ("滑动窗口，搜索选层", -5.69, "s2"), ("DSA，替换所有层", -0.35, "s1")]):
    y = 18 + i * 32
    f.text(220, y + 14, n, "lab2", "end")
    f.raw(f'<rect class="{k}f" x="{ax.X(v):.1f}" y="{y}" width="{ax.X(0)-ax.X(v):.1f}" height="20" rx="3"/>')
    f.text(650, y + 14, f"{v:.2f}".replace("-", "−"), "lab2")
f.save(out("glm-attn-ablation"))

# ---------- Qwen ----------

# Token-level vs response-level correction in off-policy RL (illustrative numbers)
toks = [("设", 1.02), ("x", 0.97), ("=", 1.01), ("3", 0.96), ("，", 1.00), ("等等", 1.60), ("，", 0.99), ("不对", 0.66)]
f = Fig(720, 268, "GRPO 给每个 token 各算一个比值，GSPO 给整条回答算一个比值")
import math
gm = math.exp(sum(math.log(r) for _, r in toks) / len(toks))
for k, (ttl, note, note2, vals) in enumerate((
        ("GRPO：每个 token 各用各的比值", "比值波动较大", "橙色超过上界，被截断", [r for _, r in toks]),
        ("GSPO：整条回答共用一个比值", "比值完全相同", "偏离过大时，整条舍弃", [gm] * len(toks)))):
    y0 = 14 + k * 130
    f.text(8, y0 + 8, ttl, "lab")
    f.text(8, y0 + 28, note, "lab2")
    f.text(8, y0 + 46, note2, "lab2")
    base = y0 + 88
    Y = lambda r: base - r * 46
    f.raw(f'<line class="ref" x1="230" x2="708" y1="{Y(1):.1f}" y2="{Y(1):.1f}"/>')
    for i, ((w, _), r) in enumerate(zip(toks, vals)):
        x = 238 + i * 59
        hot = r > 1.2
        f.raw(f'<rect class="{"s2f" if hot else "s1f"}" x="{x}" y="{Y(r):.1f}" width="40" height="{base-Y(r):.1f}" rx="3" style="opacity:{0.85 if hot else 0.75}"/>')
        f.raw(f'<text class="tick" x="{x+20}" y="{Y(r)-7:.1f}" text-anchor="middle" style="paint-order:stroke;stroke:var(--card);stroke-width:5px;stroke-linejoin:round">{r:.2f}</text>')
        f.text(x + 20, base + 17, w, "lab2", "middle")
    f.raw(f'<line class="axis" x1="230" x2="708" y1="{base}" y2="{base}"/>')
f.save(out("qwen-gspo"))


hbars("qwen-1m", "Qwen2.5-14B-1M 逐阶段扩展上下文时的 RULER 128K 分数",
      [("训练到 32K", 37.6, "s2"), ("训练到 64K", 56.0, "s1"), ("训练到 128K", 83.8, "s1"), ("训练到 256K", 87.6, "s3")],
      0, 100, [0, 25, 50, 75, 100],
      "", fmt="{:.1f}", lw=150)

# Residual ablation of Qwen3.8-Flash-Next: what each step changes, in loss and downstream (Table 5 of 2608.30320)
steps = [
    ("加宽为 4 条通道", "读写用固定权重", 0.021, 1.58),
    ("读写改为动态", "权重由当前 token 决定", 0.002, 1.98),
    ("逐维度读，去掉混合", "即采用的 GR", 0.004, 0.19),
]
f = Fig(720, 206, "Qwen3.8-Flash-Next 残差改动每一步带来的损失下降和下游提升")
LX, LW, RX, RW, top, rh = 176, 200, 452, 200, 44, 48
f.text(LX, 22, "训练损失下降", "lab")
f.text(RX, 22, "下游平均分提升", "lab")
for i, (n, sub, dl, ds) in enumerate(steps):
    y = top + i * rh
    f.text(LX - 12, y + 16, n, "lab2", "end", weight=600)
    f.text(LX - 12, y + 33, sub, "tick", "end")
    for x0, w, v, vmax, c, t in ((LX, LW, dl, 0.0225, "s2", f"{dl:.3f}"), (RX, RW, ds, 2.12, "s1", f"+{ds:.2f}")):
        bw = v / vmax * w
        f.raw(f'<rect class="{c}f" x="{x0}" y="{y+8}" width="{bw:.1f}" height="22" rx="3"/>')
        f.text(x0 + bw + 7, y + 24, t, "lab2")
yb = top + rh * len(steps)
for x0 in (LX, RX):
    f.raw(f'<line class="axis" x1="{x0}" x2="{x0}" y1="{top}" y2="{yb-8}"/>')
f.text(LX, yb + 10, "普通残差 1.617 → GR 1.590", "tick")
f.text(RX, yb + 10, "普通残差 50.91 → GR 54.66", "tick")
f.save(out("qwen-gr"))

# ---------- MiniMax ----------

# M4: one vector serves as both K and V for all 128 heads. Left: storage per token and layer.
# Right: change after tying K and V at two head widths (Table 1 of 2612.07395)
f = Fig(720, 236, "MSA2 的共享历史：存储降到四分之一；头宽 128 时合一会掉分，加宽到 256 后不再掉分")
f.text(8, 22, "每个 token 在每层要存的数", "lab")
f.text(8, 54, "M3：4 组头，各存一份 K 和 V", "lab2")
for i in range(8):
    f.box(8 + i * 38, 64, 34, 30, "KV"[i % 2], "s1" if i % 2 == 0 else "s3", cls="lab2", rx=4)
f.text(8, 114, "8 份 × 128 维 = 1024", "tick")
f.text(8, 156, "M4：128 个头共用一份，K 和 V 合一", "lab2")
f.box(8, 166, 72, 30, "K = V", "s2", cls="lab2", rx=4)
f.text(8, 216, "1 份 × 256 维 = 256", "tick")
f.text(376, 22, "K 和 V 合一之后，成绩变化（分）", "lab")
zx, sc, top, rh = 584, 25, 50, 40
f.raw('<rect class="s2f" x="376" y="35" width="10" height="10" rx="2"/>'); f.text(391, 44, "头宽 128", "tick")
f.raw('<rect class="s1f" x="452" y="35" width="10" height="10" rx="2"/>'); f.text(467, 44, "头宽 256", "tick")
rows = (("MMLU", -1.2, 1.5), ("BBH", -1.6, 0.5), ("GSM8K", -3.6, 0.5), ("BigCodeBench", -2.6, 0.9))
for i, (n, a, b) in enumerate(rows):
    y = top + 10 + i * rh
    f.text(456, y + 15, n, "lab2", "end")
    f.raw(f'<rect class="s2f" x="{zx+a*sc:.1f}" y="{y}" width="{-a*sc:.1f}" height="22" rx="3"/>')
    f.raw(f'<rect class="s1f" x="{zx}" y="{y}" width="{b*sc:.1f}" height="22" rx="3"/>')
    f.text(zx + a * sc - 6, y + 15, f"−{-a:.1f}", "tick", "end")
    f.text(zx + b * sc + 6, y + 15, f"+{b:.1f}", "tick")
f.raw(f'<line class="axis" x1="{zx}" x2="{zx}" y1="{top}" y2="{top+8+rh*len(rows)}"/>')
f.save(out("minimax-kvshare"))


f = Fig(720, 186, "lightning attention：块内用左乘，块间用右乘")
for i in range(4):
    x = 30 + i * 110
    f.box(x, 46, 96, 40, f"块 {i+1}", "s1" if i == 3 else "soft", cls="lab2", rx=5)
f.text(250, 32, "长度为 n 的序列切成大小为 B 的块", "lab2", "middle")
f.box(470, 26, 230, 62, "块内：(Q Kᵀ ⊙ 掩码) V", "s2", cls="lab2", sub="小块上的普通注意力，O(B²d)")
f.box(470, 106, 230, 62, "块间：Q · KV", "s3", cls="lab2", sub="KV 是之前所有块累积的 d×d 状态")
f.arrow(456, 62, 470, 57); f.arrow(456, 78, 470, 122)
f.box(30, 116, 316, 40, "KV ← KV + KᵀV（每块更新一次状态）", "s3", cls="lab2", rx=6)
f.arrow(346, 136, 470, 136, dash=True)
f.save(out("minimax-lightning"))

# gradient weight of a token (positive advantage) as a function of its importance ratio, eps = 0.2
f = Fig(720, 232, "重要性比值超过上界时，PPO 与 GRPO 的梯度权重归零，CISPO 的停在上界")
for x0, title, cls in ((56, "PPO / GRPO：越界的 token 不再更新", "s2"), (412, "CISPO：越界的 token 按上界更新", "s1")):
    ax = f.axes(x0, x0 + 280, 44, 184, (0, 3), (0, 1.6))
    f.text(x0 + 140, 22, title, "lab", "middle")
    ax.grid(xticks=(0, 1, 2, 3), yticks=(0, 0.5, 1, 1.5), yfmt=lambda v: f"{v:g}")
    f.text(x0 + 280, 216, "新旧概率之比 r", "tick", "end")
    ax.vref(1.2)
    ax.text(1.2, 1.6, "1+ε", "tick", dx=5, dy=9)
    if cls == "s2":
        ax.line([(0, 0), (1.2, 1.2)], cls); ax.line([(1.2, 0), (3, 0)], cls)
        ax.line([(1.2, 1.2), (1.2, 0)], cls, dash="3 4")
        ax.dot(2.2, 0, cls, r=5); ax.text(2.2, 0, "Wait 等 token：权重为 0", "lab2", "middle", dy=-14)
    else:
        ax.line([(0, 0), (1.2, 1.2), (3, 1.2)], cls)
        ax.dot(2.2, 1.2, cls, r=5); ax.text(2.2, 1.2, "同一个 token：权重为 1.2", "lab2", "middle", dy=22)
f.text(56, 36, "梯度权重", "tick", "middle")
f.text(412, 36, "梯度权重", "tick", "middle")
f.save(out("minimax-cispo"))

# M2 technical report, Table 2: full attention baseline vs. hybrid sliding-window attention (pretraining evals)
groups = [
    ("标准基准", [("MMLU", 85.5, 85.6), ("MATH", 60.3, 60.3)]),
    ("32K 检索", [("RULER CWE（找常见词）", 99.0, 99.0), ("RULER MQ（多针检索）", 99.0, 99.0)]),
    ("128K 检索", [("RULER CWE（找常见词）", 90.0, 72.0), ("RULER MQ（多针检索）", 99.0, 93.0)]),
    ("上下文学习", [("HELMET ICL", 75.8, 72.7), ("MTOB（译成英语）", 60.0, 45.0), ("MTOB（从英语译出）", 44.8, 27.2)]),
]
rh, gap, top = 25, 10, 44
n = sum(len(r) for _, r in groups)
yb = top + rh * n + gap * (len(groups) - 1)
f = Fig(720, yb + 30, "全注意力与滑动窗口混合注意力在九项预训练评测上的得分对比")
X = lambda v: 262 + (v - 20) / 80 * 396
dot = lambda x, y: f.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" class="s1f" style="stroke:var(--card);stroke-width:1.5"/>')
dia = lambda x, y: f.raw(f'<path d="M{x:.1f},{y-6:.1f} L{x+6:.1f},{y:.1f} L{x:.1f},{y+6:.1f} L{x-6:.1f},{y:.1f} Z" class="s2f" style="stroke:var(--card);stroke-width:1.5"/>')
dot(270, 18); f.text(282, 22, "全注意力", "lab2")
dia(364, 18); f.text(376, 22, "滑动窗口混合", "lab2")
for v in (20, 40, 60, 80, 100):
    f.raw(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-6}" y2="{yb}"/>')
    f.text(X(v), yb + 17, str(v), "tick", "middle")
y = top
for gi, (g, rows) in enumerate(groups):
    if gi:
        f.raw(f'<line class="grid" x1="16" x2="690" y1="{y - gap/2:.1f}" y2="{y - gap/2:.1f}"/>')
    f.text(16, y + rh / 2 + 4, g, "lab2", weight=600)
    for name, a, b in rows:
        cy = y + rh / 2
        f.text(248, cy + 4, name, "lab2", "end")
        if abs(a - b) < 0.5:
            x = X(b)
            f.raw(f'<path d="M{x:.1f},{cy-9.5:.1f} L{x+9.5:.1f},{cy:.1f} L{x:.1f},{cy+9.5:.1f} L{x-9.5:.1f},{cy:.1f} Z" class="s2f"/>')
            dot(X(a), cy)
            f.text(x - 15, cy + 4, f"均为 {a:.1f}" if a == b else f"{a:.1f} / {b:.1f}", "lab2", "end")
        else:
            f.raw(f'<line x1="{X(b):.1f}" x2="{X(a):.1f}" y1="{cy}" y2="{cy}" style="stroke:var(--muted);stroke-width:2;opacity:.55"/>')
            dia(X(b), cy); dot(X(a), cy)
            f.text(X(b) - 11, cy + 4, f"{b:.1f}", "lab2", "end")
            f.text(X(a) + 10, cy + 4, f"{a:.1f}", "lab2")
        y += rh
    y += gap
f.save(out("minimax-swa"))

# ---------- outro: how fast each practice spread (month of the first model covered in this part that uses it) ----------
LAB = {"D": ("DeepSeek", "#4a65f2"), "K": ("Kimi", "#b8591a"), "G": ("GLM", "#228458"), "Q": ("Qwen", "#8560c8"), "M": ("MiniMax", "#ca4172"), "X": ("MiMo", "#9c6c00")}
spread = [
    ("MLA", [("D", 2405, "V2"), ("K", 2502, "Moonlight"), ("G", 2602, "GLM-5")]),
    ("无辅助损失负载均衡", [("D", 2412, "V3"), ("K", 2502, "Moonlight"), ("G", 2507, "GLM-4.5"), ("M", 2510, "M2"), ("X", 2512, "MiMo-V2-Flash")]),
    ("MTP", [("D", 2412, "V3"), ("X", 2504, "MiMo-7B"), ("G", 2507, "GLM-4.5"), ("Q", 2509, "Qwen3-Next"), ("M", 2510, "M2"), ("K", 2607, "K3")]),
    ("只看结果的推理 RL", [("D", 2501, "R1"), ("K", 2501, "k1.5"), ("Q", 2504, "Qwen3"), ("X", 2504, "MiMo-7B"), ("M", 2506, "M1"), ("G", 2507, "GLM-4.5")]),
    ("线性注意力混合", [("M", 2501, "MiniMax-01"), ("Q", 2509, "Qwen3-Next"), ("K", 2510, "Kimi Linear"), ("G", 2608, "GLM-5.3-Flash")]),
    ("Muon", [("K", 2502, "Moonlight"), ("G", 2507, "GLM-4.5"), ("D", 2604, "V4"), ("Q", 2608, "Qwen3.8-Flash-Next"), ("X", 2609, "MiMo-V2.6"), ("M", 2612, "M4")]),
    ("稀疏注意力", [("D", 2509, "V3.2-Exp"), ("G", 2602, "GLM-5"), ("M", 2606, "M3"), ("Q", 2608, "Qwen3.8-Flash-Next"), ("K", 2610, "K3.1 Pro")]),
    ("Per-Head Muon", [("G", 2602, "GLM-5"), ("K", 2607, "K3"), ("Q", 2608, "Qwen3.8-Flash-Next"), ("D", 2609, "V4.1-Flash"), ("M", 2612, "M4")]),
    ("MOPD", [("X", 2512, "MiMo-V2-Flash"), ("G", 2602, "GLM-5"), ("D", 2604, "V4"), ("K", 2607, "K3"), ("M", 2612, "M4")]),
    ("改造残差连接", [("D", 2604, "V4"), ("K", 2607, "K3"), ("G", 2608, "GLM-5.3-Flash"), ("Q", 2608, "Qwen3.8-Flash-Next")]),
    ("conditional memory", [("Q", 2608, "Qwen3.8-Flash-Next"), ("D", 2609, "V4.1-Flash")]),
]
mon = lambda ym: (ym // 100 - 24) * 12 + ym % 100 - 1  # months since 2024-01
x0, x1, rh, y0 = 168, 700, 38, 46
X = lambda ym: x0 + (mon(ym) - mon(2405)) / (mon(2612) - mon(2405)) * (x1 - x0)
yb = y0 + rh * len(spread)
f = Fig(720, yb + 26, "同一个做法在六家之间传开的时间：每行一个做法，圆点是各家首次用上它的月份")
for k, (c, (name, col)) in enumerate(LAB.items()):
    lx = (172, 278, 356, 432, 512, 610)[k]
    f.raw(f'<circle cx="{lx}" cy="16" r="8.5" style="fill:{col}"/>')
    f.raw(f'<text x="{lx}" y="20" text-anchor="middle" style="fill:#fff;font-size:11px;font-weight:600">{c}</text>')
    f.text(lx + 14, 20, name, "lab2")
for ym, lab in ((2501, "2025"), (2601, "2026")):
    f.raw(f'<line class="grid" x1="{X(ym):.1f}" x2="{X(ym):.1f}" y1="{y0-6}" y2="{yb}"/>')
    f.text(X(ym), yb + 17, lab, "tick", "middle")
f.text(x0, yb + 17, "2024.05", "tick", "middle"); f.text(x1, yb + 17, "2026.12", "tick", "middle")
for i, (name, pts) in enumerate(spread):
    cy = y0 + i * rh + rh / 2
    f.text(x0 - 22, cy + 4.5, name, "lab", "end")
    f.raw(f'<line x1="{X(pts[0][1]):.1f}" x2="{X(pts[-1][1]):.1f}" y1="{cy}" y2="{cy}" style="stroke:var(--muted);stroke-width:2;opacity:.35"/>')
    for ym in sorted({p[1] for p in pts}):
        same = [p for p in pts if p[1] == ym]
        for k, (c, _, model) in enumerate(same):
            dy = (k - (len(same) - 1) / 2) * 17.4
            f.raw(f'<circle cx="{X(ym):.1f}" cy="{cy+dy:.1f}" r="8.5" style="fill:{LAB[c][1]}"><title>{model}，20{ym//100}.{ym%100:02d}</title></circle>')
            f.raw(f'<text x="{X(ym):.1f}" y="{cy+dy+4:.1f}" text-anchor="middle" style="fill:#fff;font-size:11px;font-weight:600;pointer-events:none">{c}</text>')
f.save(out("labs-adopt"))

# ---------- outro: values each token leaves in the long-term history, from the public configs ----------
# full attention: layers x values per layer; sparse attention also keeps index keys; fixed-size states and sliding windows are not counted
kept = [
    ("D", [("67B", "2023.11", 95 * 8 * 128 * 2, "GQA"),
           ("V2", "2024.05", 60 * 576, "换成 MLA"),
           ("V3.2", "2025.12", 42944, "多存一份索引"),
           ("V4-Flash", "2026.04", 21 * (128 + 32) + 20 * 4, "几个 token 并成一条"),
           ("V4.1-Flash", "2026.09", 3 * (256 + 64) + (512 + 128), "再让几层共用一份")]),
    ("K", [("K2", "2025.07", 61 * 576, "MLA"),
           ("K3", "2026.07", 24 * 576, "3/4 的层改用线性注意力"),
           ("K3.1 Pro", "2026.10", 24 * (576 + 128), "其余的层换成 DSA，另存索引")]),
    ("G", [("GLM-4.5", "2025.07", 92 * 8 * 128 * 2, "GQA"),
           ("GLM-5", "2026.02", 78 * (576 + 128), "换成 MLA，另存索引"),
           ("GLM-5.2", "2026.06", 78 * 576 + 21 * 128, "相邻几层共用索引"),
           ("GLM-5.3-Flash", "2026.08", 11 * (512 + 32), "3/4 的层改用线性注意力")]),
    ("Q", [("Qwen2.5-72B", "2024.09", 80 * 8 * 128 * 2, "GQA"),
           ("Qwen3-235B", "2025.04", 94 * 4 * 128 * 2, "GQA，组数减半"),
           ("Qwen3.5-397B", "2026.02", 15 * 2 * 256 * 2, "3/4 的层改用线性注意力"),
           ("3.8-Flash-Next", "2026.08", 12 * (2 * 256 * 2 + 32), "其余的层换成稀疏注意力")]),
    ("M", [("MiniMax-01", "2025.01", 10 * 8 * 128 * 2, "7/8 的层是线性注意力"),
           ("M2", "2025.10", 62 * 8 * 128 * 2, "退回全注意力"),
           ("M3", "2026.06", 68736, "头的组数减半，另存索引"),
           ("M4", "2026.12", 68 * (256 + 32), "全部头共用一份")]),
    ("X", [("MiMo-7B", "2025.04", 36 * 8 * 128 * 2, "GQA"),
           ("V2-Flash", "2025.12", 9 * 4 * (192 + 128), "约 4/5 的层改用滑动窗口"),
           ("V2.6-Pro", "2026.09", 10 * 8 * (192 + 128), "6/7 的层改用滑动窗口")]),
]
x0, x1, y0, rh, gap = 262, 540, 14, 21, 12
X = lambda v: x0 + (math.log10(v) - 3) / (math.log10(2e5) - 3) * (x1 - x0)
yb = y0 + rh * sum(len(r) for _, r in kept) + gap * (len(kept) - 1)
f = Fig(720, yb + 26, "六家各代模型里，每个 token 在长期历史中留下多少个数，对数刻度：DeepSeek 从 194,560 降到 1,600，MiniMax M2 退回全注意力后一度回升到 126,976")
for v, lab in ((1e3, "1 千"), (1e4, "1 万"), (1e5, "10 万")):
    f.raw(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{y0-4}" y2="{yb+2}"/>')
    f.text(X(v), yb + 18, lab, "tick", "middle")
y = y0
for c, rows in kept:
    name, col = LAB[c]
    f.raw(f'<circle cx="14" cy="{y+rh/2:.1f}" r="5" style="fill:{col}"/>')
    f.text(26, y + rh / 2 + 4.5, name, "lab")
    pts = [(X(v), y + (i + .5) * rh) for i, (_, _, v, _) in enumerate(rows)]
    f.raw('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + f'" style="fill:none;stroke:{col};stroke-width:1.6;opacity:.4"/>')
    for (m, d, v, note), (px, py) in zip(rows, pts):
        f.text(102, py + 4.5, m, "lab2")
        f.text(246, py + 4.5, d, "tick", "end")
        f.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" style="fill:{col};stroke:var(--card);stroke-width:2"/>')
        f.raw(f'<text class="lab2" x="{px+11:.1f}" y="{py+4.5:.1f}" style="paint-order:stroke;stroke:var(--card);stroke-width:4px;stroke-linejoin:round"><tspan style="font-weight:600;fill:var(--text)">{v:,}</tspan><tspan dx="7" style="font-size:11.5px">{note}</tspan></text>')
    y += rh * len(rows) + gap
f.save(out("outro-kept"))

# ---------- MiMo ----------

# Sliding window on a 32B dense model: change against full attention at two window sizes (Tables 2, 3 of 2601.02780)
rows = [("MMLU", 1.0, 1.0), ("BBH", 1.4, 0.2), ("GSM-Infinite", 5.0, 4.9), ("NoLiMa", 1.5, -11.2), ("RULER-32k", 0.0, -4.7), ("MRCR", 1.9, -12.9)]
note = ["知识问答", "综合推理", "长文中的数学题", "没有关键词的检索", "32K 检索", "多次出现的内容中找指定的一次"]
top, rh, gap = 44, 44, 12
yb = top + rh * len(rows) + gap
f = Fig(720, yb + 28, "窗口取 128 时，六项评测都不低于全注意力；取 512 时，三项长上下文评测明显落后")
X = lambda v: 520 + v * 19.5
f.raw('<rect class="s1f" x="262" y="9" width="11" height="11" rx="2"/>'); f.text(279, 19, "窗口 128", "lab2")
f.raw('<rect class="s2f" x="354" y="9" width="11" height="11" rx="2"/>'); f.text(371, 19, "窗口 512", "lab2")
f.text(704, 19, "相对全注意力的变化（分）", "tick", "end")
for v in (-12, -8, -4, 4, 8):
    f.raw(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-8}" y2="{yb}"/>')
    f.text(X(v), yb + 18, f"+{v}" if v > 0 else f"−{-v}", "tick", "middle")
f.text(X(0), yb + 18, "0", "tick", "middle")
for i, (n, a, b) in enumerate(rows):
    y = top + i * rh + (gap if i > 1 else 0)
    if i == 2:
        f.raw(f'<line class="grid" x1="16" x2="704" y1="{y-gap/2-3}" y2="{y-gap/2-3}"/>')
    f.text(16, y + 16, n, "lab2", weight=600)
    f.text(16, y + 32, note[i], "tick")
    for j, (v, c) in enumerate(((a, "s1"), (b, "s2"))):
        yy = y + 4 + j * 17
        w = abs(v) * 19.5
        if v:
            f.raw(f'<rect class="{c}f" x="{X(min(v, 0)):.1f}" y="{yy}" width="{w:.1f}" height="14" rx="2"/>')
        lab = f"+{v:.1f}" if v > 0 else (f"−{-v:.1f}" if v < 0 else "0.0")
        f.text(X(v) + (6 if v >= 0 else -6), yy + 11.5, lab, "tick", "start" if v >= 0 else "end")
f.raw(f'<line class="axis" x1="{X(0)}" x2="{X(0)}" y1="{top-8}" y2="{yb}"/>')
f.save(out("mimo-swa"))

# MOPD on V2-Flash: student before and after, best teacher (Table 7 of 2601.02780)
groups = [
    ("教师由 RL 得到", [("HMMT 2025", 76.9, 82.6, 84.4), ("AIME 2025", 89.3, 93.9, 94.1), ("LiveCodeBench", 77.5, 82.6, 83.2),
                    ("τ²-Bench", 75.9, 79.6, 80.3), ("SWE-bench Verified", 67.8, 74.2, 73.4)]),
    ("教师由 SFT 得到", [("BrowseComp", 42.5, 51.7, 45.4)]),
    ("没有专门的教师", [("GPQA", 84.9, None, 84.3), ("创意写作", 90.1, None, 86.2)]),
]
rh, gap, top = 30, 12, 42
n = sum(len(r) for _, r in groups)
yb = top + rh * n + gap * (len(groups) - 1)
f = Fig(720, yb + 28, "合并前后学生与教师的成绩：由强化学习教师指导的五项都接近或超过教师，BrowseComp 只补上一小半差距，创意写作下降")
X = lambda v: 262 + (v - 35) / 65 * 366
ring = lambda x, y: f.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" style="fill:var(--card);stroke:var(--s1);stroke-width:2"/>')
dot = lambda x, y: f.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" class="s1f"/>')
bar = lambda x, y: f.raw(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{y-10:.1f}" y2="{y+10:.1f}" style="stroke:var(--s2);stroke-width:3"/>')
ring(262, 16); f.text(274, 20, "蒸馏前的学生", "lab2")
dot(384, 16); f.text(396, 20, "蒸馏后的学生", "lab2")
bar(506, 16); f.text(516, 20, "最好的教师", "lab2")
f.text(700, 20, "教师得分", "tick", "end")
for v in (40, 50, 60, 70, 80, 90, 100):
    f.raw(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{top-6}" y2="{yb}"/>')
    f.text(X(v), yb + 17, str(v), "tick", "middle")
y = top
for gi, (g, rows) in enumerate(groups):
    if gi:
        f.raw(f'<line class="grid" x1="16" x2="704" y1="{y-gap/2:.1f}" y2="{y-gap/2:.1f}"/>')
    f.text(16, y + rh / 2 + 4, g, "tick")
    for name, a, t, b in rows:
        cy = y + rh / 2
        f.text(248, cy + 4, name, "lab2", "end")
        f.raw(f'<line x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{cy}" y2="{cy}" style="stroke:var(--s1);stroke-width:2;opacity:.5"/>')
        if t:
            bar(X(t), cy)
        ring(X(a), cy); dot(X(b), cy)
        lo, hi = min(a, b), max(a, b)
        if t and hi < t < hi + 6:
            hi = t  # keep the number clear of the teacher mark
        f.text(X(lo) - 11, cy + 4, f"{lo:.1f}", "tick", "end")
        f.text(X(hi) + (7 if t and t - hi > 6 else 11), cy + 4, f"{b:.1f}" if b >= a else f"{a:.1f}", "tick")
        f.text(700, cy + 4, f"{t:.1f}" if t else "—", "tick", "end")
        y += rh
    y += gap
f.save(out("mimo-mopd"))

# Distilling long tasks: a full student rollout drifts away from what the teacher knows;
# single turns continued from a finished trajectory do not (illustrative)
f = Fig(720, 262, "学生从头写到尾时错误逐轮累积；从写好的轨迹中截断、只续写一轮时，每次都从教师熟悉的状态开始")
bw, bh, step, x0 = 74, 30, 94, 150
f.text(16, 22, "整条轨迹都由学生写", "lab")
ops = (.08, .18, .28, .38, .48)
for i in range(5):
    x = x0 + i * step
    f.raw(f'<rect x="{x}" y="38" width="{bw}" height="{bh}" rx="6" style="fill:var(--s2);fill-opacity:{ops[i]*.5:.2f};stroke:var(--s2);stroke-width:1.4"/>')
    f.text(x + bw / 2, 57, f"第 {i+1} 轮", "lab2", "middle", weight=600 if i > 2 else 400)
    if i:
        f.arrow(x - (step - bw), 53, x, 53)
f.text(x0, 88, "前面的偏差逐轮累积，后面的状态离教师熟悉的范围越来越远，打分不再可靠", "tick")
f.raw('<line class="grid" x1="16" x2="704" y1="106" y2="106"/>')
f.text(16, 130, "从写好的轨迹续写", "lab")
f.text(16, 165, "教师或示范", "lab2"); f.text(16, 219, "学生", "lab2")
for i in range(5):
    x = x0 + i * step
    f.box(x, 146, bw, bh, f"第 {i+1} 轮", "s1", cls="lab2", rx=6)
    if i:
        f.arrow(x - (step - bw), 161, x, 161)
    f.box(x, 200, bw, bh, f"第 {i+1} 轮", "s3", cls="lab2", rx=6)
    if i:
        f.arrow(x - step + bw - 6, 176, x + 6, 200)
f.text(x0, 250, "每次只写一轮，写完由教师逐个 token 评价，下一轮仍从写好的历史接起", "tick")
f.save(out("mimo-prefix"))
