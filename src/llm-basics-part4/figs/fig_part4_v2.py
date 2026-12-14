"""Figures added in the second pass over Part 4: roadmaps, ablation charts and mechanism sketches."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)
out = lambda n: os.path.join(here, n + ".svg")


def hbars(name, label, rows, xmin, xmax, ticks, note, fmt="{:g}", lw=210, W=720, tfmt="{:g}"):
    """Horizontal bar chart. rows: (label, value, cls)."""
    top, rh = 16, 34
    h = top + rh * len(rows) + 54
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
    f.text(20, h - 12, note, "lab2")
    f.save(out(name))


# ---------- ch27: DeepSeek main line ----------
f = Fig(720, 448, "DeepSeek 主干六代：每一代解决上一代留下的问题")
gens = [
    ("DeepSeek LLM", "2024.01", "怎样定超参数、分配算力", "scaling law 拟合学习率与 batch", "67B 稠密：训练、推理都贵"),
    ("V2", "2024.05", "每个 token 的计算和 KV cache", "DeepSeekMoE + MLA", "三项辅助损失；跨卡通信重"),
    ("V3", "2024.12", "均衡损失干扰；H800 带宽受限", ("无辅助损失均衡、MTP", "FP8、DualPipe"), "推理能力从哪里来"),
    ("R1", "2025.01", "只用规则奖励能否激发推理", "GRPO + 规则奖励 + 多阶段", "不会用工具；长思维链太贵"),
    ("V3.1 / V3.2", "2025.08–12", "长上下文成本；Agent 能力", ("DSA 稀疏注意力", "Agent 任务合成 + RL"), "128K 上限；知识广度不足"),
    ("V4 / V4.1", "2026.04–11", "1M 上下文的 KV cache 与计算", "CSA/HCA、mHC、Muon、CED", "鲁棒性边界待刻画"),
]
f.text(150, 20, "要解决的问题", "lab", "middle")
f.text(395, 20, "关键做法", "lab", "middle")
f.text(620, 20, "留给下一代的问题", "lab", "middle")
for i, (n, d, p, m, l) in enumerate(gens):
    y = 32 + i * 68
    f.text(14, y + 20, n, "lab2", weight=600)
    f.text(14, y + 38, d, "tick")
    f.box(110, y, 170, 46, p, "soft", cls="lab2", rx=6)
    if isinstance(m, tuple):
        f.box(300, y, 190, 46, m[0], "s1", cls="lab2", rx=6, sub=m[1])
    else:
        f.box(300, y, 190, 46, m, "s1", cls="lab2", rx=6)
    f.box(510, y, 195, 46, l, "s2", cls="lab2", rx=6)
    f.arrow(280, y + 23, 300, y + 23)
    f.arrow(490, y + 23, 510, y + 23)
    if i < len(gens) - 1:
        f.arrow(607, y + 46, 200, y + 68, dash=True)
f.text(20, 440, "虚线：上一代留下的问题，成为下一代要解决的问题。", "lab2")
f.save(out("ds-roadmap"))

# ---------- Kimi ----------
# KDA vs GDN forgetting
f = Fig(720, 250, "Gated DeltaNet 与 KDA 的遗忘方式")
def state(x, y, title, sub, shades):
    f.text(x + 110, y - 10, title, "lab", "middle")
    for r in range(6):
        for c in range(6):
            op = shades[c]
            f.raw(f'<rect x="{x + c*36}" y="{y + r*22}" width="34" height="20" rx="2" class="s1f" style="opacity:{op}"/>')
    f.text(x + 110, y + 150, sub, "lab2", "middle")
state(40, 40, "Gated DeltaNet：每个头一个遗忘系数", "整块状态按同一个比例衰减", [0.45] * 6)
state(420, 40, "KDA：每个通道一个遗忘系数", "有的维度长记，有的维度快忘", [0.9, 0.25, 0.6, 0.15, 0.75, 0.4])
f.text(20, 238, "状态 S 是 d×d 的矩阵（颜色深浅表示保留的比例）。KDA 把标量门 α 换成对角矩阵 Diag(α)，其余的 delta 更新规则不变。", "lab2")
f.save(out("kimi-kda"))

hbars("kimi-ratio", "Kimi Linear 的混合比例消融",
      [("全 MLA（0:1）", 5.77, "s2"), ("1:1", 5.66, "s1"), ("3:1（采用）", 5.65, "s3"),
       ("7:1", 5.70, "s1"), ("15:1", 5.82, "s1")],
      5.5, 5.9, [5.5, 5.6, 5.7, 5.8, 5.9],
      "KDA 层 : MLA 层，同 FLOPs 的小模型，分布外验证集困惑度（越低越好）。线性层太少或太多都变差。", fmt="{:.2f}", lw=170, tfmt="{:.1f}")

f = Fig(720, 236, "标准残差与块级注意力残差（AttnRes）")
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
f.text(20, 224, "K3：93 层分成 8 块，每层用一个可学习的查询向量对各块输出做注意力，只多存 8 个向量，而不是全部 93 层的输出。", "lab2")
f.save(out("kimi-attnres"))

# ---------- GLM ----------
hbars("glm-attn-ablation", "GLM 在 9B 模型上比较的高效注意力（RULER 128K）",
      [("全注意力（基线）", 75.28, "s2"), ("滑动窗口交错", 44.93, "s1"),
       ("搜索选层的滑动窗口", 69.59, "s1")],
      0, 80, [0, 20, 40, 60, 80],
      "把部分层换成滑动窗口，长上下文检索大幅下降；按搜索结果选择保留哪些层，仍差近 6 分。GLM-5 因此选了 DSA。", fmt="{:.2f}", lw=180, tfmt="{:g}")

f = Fig(720, 210, "GLM-5 的后训练流水线")
st = [("SFT", "交错思考、保留思考", "soft"), ("推理 RL", "GRPO + IcePop", "s1"),
      ("Agent RL", "完全异步，1 万+ 环境", "s1"), ("通用 RL", "规则 + ORM + GRM", "s1")]
for i, (a, b, k) in enumerate(st):
    x = 20 + i * 178
    f.box(x, 40, 150, 60, a, k, sub=b)
    if i: f.arrow(x - 28, 70, x, 70)
f.box(198, 130, 506, 40, "跨阶段在线蒸馏：以前面各阶段的最终模型为教师，拉回被后面阶段冲掉的能力", "s3", cls="lab2", rx=6)
for i in range(1, 4):
    f.arrow(95 + i * 178, 130, 95 + i * 178, 100, dash=True)
f.text(20, 198, "顺序做多阶段 RL，后一阶段会让前一阶段的能力回退；在线蒸馏的优势项为 log(π_teacher / π_train)。", "lab2")
f.save(out("glm-posttrain"))

# ---------- Qwen ----------
f = Fig(720, 214, "门控注意力对注意力汇点和训练稳定性的影响")
ax = f.axes(110, 330, 40, 170, (0, 2), (0, 60))
ax.grid(yticks=[0, 20, 40, 60], yfmt=lambda v: f"{v}%")
ax.bar(0.55, 0.6, 46.7, "s2"); ax.bar(1.45, 0.6, 4.8, "s1")
ax.text(0.55, 46.7, "46.7%", "lab2", "middle", dy=-6); ax.text(1.45, 4.8, "4.8%", "lab2", "middle", dy=-6)
f.text(171, 188, "基线", "lab2", "middle"); f.text(269, 188, "加门控", "lab2", "middle")
f.text(220, 22, "首 token 平均得到的注意力", "lab2", "middle")
ax = f.axes(470, 690, 40, 170, (0, 2), (6.5, 10))
ax.grid(yticks=[7, 8, 9], yfmt=lambda v: f"{v}")
ax.bar(0.55, 0.6, 9.195, "s2", base=6.5); ax.bar(1.45, 0.6, 7.288, "s1", base=6.5)
ax.text(0.55, 9.195, "9.20", "lab2", "middle", dy=-6); ax.text(1.45, 7.288, "7.29", "lab2", "middle", dy=-6)
f.text(531, 188, "基线，LR 8e-3", "lab2", "middle"); f.text(629, 188, "门控，LR 4e-3", "lab2", "middle")
f.text(580, 22, "1.7B、48 层、400B token 的困惑度", "lab2", "middle")
f.text(20, 208, "注意力输出后加一个 sigmoid 门（每个头独立），模型不必再把注意力“倒”到首 token 上，也能用更大的学习率稳定训练。", "lab2")
f.save(out("qwen-sink"))

hbars("qwen-1m", "Qwen2.5-14B-1M 逐阶段扩展上下文时的 RULER 128K 分数",
      [("训练到 32K", 37.6, "s2"), ("训练到 64K", 56.0, "s1"), ("训练到 128K", 83.8, "s1"), ("训练到 256K", 87.6, "s3")],
      0, 100, [0, 25, 50, 75, 100],
      "只靠推理时外推（YaRN、DCA）不够：128K 的成绩主要来自真正在长序列上训练；训练长度超过评测长度后仍有小幅提升。", fmt="{:.1f}", lw=150)

hbars("qwen-gr", "Qwen3.8 对残差连接的对照（25B-A3B，560B token）",
      [("普通 pre-norm 残差", 50.91, "s2"), ("mHC（静态）", 52.49, "s1"), ("mHC（动态）", 54.47, "s1"), ("门控残差 GR（采用）", 54.66, "s3")],
      48, 56, [48, 50, 52, 54, 56],
      "下游平均分。四者训练损失只差 1.617 → 1.590，下游却差近 4 分：损失会低估这类结构改动的价值。", fmt="{:.2f}", lw=170, tfmt="{:g}")

# ---------- MiniMax ----------
f = Fig(720, 250, "lightning attention：块内用左乘，块间用右乘")
for i in range(4):
    x = 30 + i * 110
    f.box(x, 50, 96, 40, f"块 {i+1}", "s1" if i == 3 else "soft", cls="lab2", rx=5)
f.text(250, 36, "长度为 n 的序列切成大小为 B 的块", "lab2", "middle")
f.box(470, 30, 230, 62, "块内：(Q Kᵀ ⊙ 掩码) V", "s2", cls="lab2", sub="小块上的普通注意力，O(B²d)")
f.box(470, 110, 230, 62, "块间：Q · KV", "s3", cls="lab2", sub="KV 是之前所有块累积的 d×d 状态")
f.arrow(422, 70, 470, 60); f.arrow(422, 80, 470, 140)
f.box(30, 120, 316, 40, "KV ← KV + K_块ᵀ V_块（每块更新一次状态）", "s3", cls="lab2", rx=6)
f.arrow(346, 140, 470, 140, dash=True)
f.text(20, 200, "因果的线性注意力若逐 token 右乘，需要一个前缀累加（cumsum），难以并行，在 GPU 上反而慢。", "lab2")
f.text(20, 222, "分块后，块内用矩阵乘法并行算掩码注意力，块间只传一个固定大小的状态，总复杂度 O(nd² + nBd)。", "lab2")
f.save(out("minimax-lightning"))

f = Fig(720, 232, "PPO 裁剪与 CISPO 裁剪的区别")
f.box(20, 30, 330, 120, "", "soft")
f.text(185, 52, "PPO / GRPO：裁掉 token 的更新", "lab", "middle")
f.text(40, 80, "重要性比值 r 超出 [1−ε, 1+ε] 且方向有利时，", "lab2")
f.text(40, 100, "该 token 的梯度直接变成 0。", "lab2")
f.text(40, 128, "“Wait”“However”等低概率反思词最易被裁掉", "lab2")
f.box(370, 30, 330, 120, "", "s3")
f.text(535, 52, "CISPO：只裁权重，不丢梯度", "lab", "middle")
f.text(390, 80, "梯度为 sg(min(r, 1+ε)) · A · ∇log π，", "lab2")
f.text(390, 100, "所有 token 都保留梯度，只是权重有上限。", "lab2")
f.text(390, 128, "sg：停止梯度，权重本身不参与求导", "lab2")
f.text(20, 186, "M1 发现长推理中关键的反思 token 往往概率低、更新后比值大，在 PPO 式裁剪下最先失去梯度。", "lab2")
f.text(20, 208, "CISPO 在 Qwen2.5-32B 的对照中用一半步数达到 DAPO 的效果；M2.5 和 M4 继续沿用。", "lab2")
f.save(out("minimax-cispo"))

# ---------- outro: who adopted what ----------
labs = ["DeepSeek", "Kimi", "GLM", "Qwen", "MiniMax"]
ideas = [
    ("MLA", ["V2 首创", "K2", "GLM-5", "", ""]),
    ("无辅助损失均衡", ["V3 首创", "K2", "GLM-4.5", "", ""]),
    ("MTP", ["V3", "K3", "GLM-4.5", "Qwen3-Next", "M2.5"]),
    ("Muon", ["V4", "Moonlight 首推", "GLM-4.5", "Qwen3.8", ""]),
    ("规则奖励的推理 RL", ["R1", "k1.5", "GLM-4.5", "Qwen3", "M1"]),
    ("细粒度稀疏注意力", ["V3.2 首创 DSA", "", "GLM-5 用 DSA", "Qwen3.8 QSA", "M3 MSA"]),
    ("线性注意力混合", ["", "Kimi Linear", "5.3-Flash", "Qwen3-Next", "01 首用，M2 弃"]),
    ("宽残差 / 残差注意力", ["V4 mHC", "K3 AttnRes", "5.3-Flash", "Qwen3.8 GR", ""]),
    ("查表记忆", ["V4.1 Engram", "", "", "Qwen3.8 n-gram", ""]),
    ("专家 + 在线蒸馏", ["V4", "K3", "GLM-5.2", "Qwen3（小模型）", "M4"]),
]
cw, x0, rh, y0 = 118, 140, 30, 40
f = Fig(720, y0 + rh * len(ideas) + 40, "各家对关键做法的采用情况")
for j, l in enumerate(labs):
    f.text(x0 + j * cw + cw / 2, 26, l, "lab", "middle")
for i, (idea, cells) in enumerate(ideas):
    y = y0 + i * rh
    f.text(x0 - 10, y + 19, idea, "lab2", "end")
    for j, c in enumerate(cells):
        if not c:
            f.raw(f'<rect x="{x0+j*cw+3}" y="{y+3}" width="{cw-6}" height="{rh-6}" rx="4" style="fill:none;stroke:var(--line);stroke-dasharray:3 3"/>')
            continue
        k = "s2" if "首" in c else "s1"
        f.box(x0 + j * cw + 3, y + 3, cw - 6, rh - 6, c, k, cls="lab2", rx=4)
f.text(20, y0 + rh * len(ideas) + 26, "橙色：最早提出并在大模型上验证；蓝色：之后采用；虚线：未公开采用。格中是首次采用的版本。", "lab2")
f.save(out("labs-adopt"))
