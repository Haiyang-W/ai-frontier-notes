"""Figures for the Kimi, GLM, Qwen and MiniMax chapters of Part 4 (and its intro / outro)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)
out = lambda n: os.path.join(here, n + ".svg")

# ---- Part 4 intro: timeline of four labs (month of first public report / release) ----
lanes = [
    ("DeepSeek", "#4d6bfe", [("V3", 2412), ("R1", 2501), ("V3.1", 2508), ("V3.2", 2512), ("V4", 2604), ("V4.1", 2609)]),
    ("Qwen", "#8b63d1", [("Qwen2", 2407), ("2.5", 2412), ("Qwen3", 2505), ("3-Next", 2509), ("3.5", 2602), ("3.8", 2608), ("Qwen4", 2612)]),
    ("Kimi", "#ef7d2d", [("k1.5", 2501), ("Moonlight", 2502), ("K2", 2507), ("Linear", 2510), ("K2 Thinking", 2511), ("K2.5", 2602), ("K3", 2607), ("K3.1", 2610)]),
    ("GLM", "#2fa36b", [("GLM-4.5", 2507), ("GLM-5", 2602), ("5.1", 2604), ("5.2", 2606), ("5.3", 2608), ("5.4", 2611)]),
    ("MiniMax", "#d6457a", [("Text-01", 2501), ("M1", 2506), ("M2", 2510), ("M2.5", 2602), ("M2.7", 2603), ("M3", 2606), ("M4", 2612)]),
    ("MiMo", "#e0a000", [("MiMo-7B", 2505), ("V2-Flash", 2512), ("V2-Pro", 2603), ("V2.5", 2604), ("V2.6", 2609)]),
    ("StepFun", "#2a9fb8", [("Step 3", 2507), ("3.5 Flash", 2602), ("3.7 Flash", 2605), ("5 Preview", 2609), ("Step 5", 2612)]),
]
def mo(ym):
    y, m = divmod(ym, 100)
    return (y - 24) * 12 + m - 6  # months since 2024-06
X0, X1 = 100, 700
X = lambda ym: X0 + mo(ym) / 31 * (X1 - X0)
top, lh = 22, 50
f = Fig(720, top + lh * len(lanes) + 26, "七家中国大模型团队的发布时间线")
for y in (2025, 2026):
    x = X((y - 2000) * 100 + 1)
    f.raw(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top-6}" y2="{top+lh*len(lanes)}"/>')
    f.text(x, top + lh * len(lanes) + 16, str(y), "tick", "middle")
f.text(X0, top + lh * len(lanes) + 16, "2024.06", "tick", "middle")
for i, (name, c, pts) in enumerate(lanes):
    y = top + i * lh + 24
    f.text(X0 - 14, y + 4, name, "lab", "end")
    f.raw(f'<line class="grid" x1="{X0}" x2="{X1}" y1="{y}" y2="{y}"/>')
    for k, (lab, ym) in enumerate(pts):
        x = X(ym)
        f.raw(f'<circle cx="{x:.1f}" cy="{y}" r="4.5" style="fill:{c}"/>')
        f.text(x, y + (-10 if k % 2 == 0 else 19), lab, "lab2", "middle")
f.save(out("labs-map"))

# ---- Qwen chapter: layer layouts ----
f = Fig(720, 320, "Qwen 各代的层结构")
rows = [
    ("Qwen3-235B-A22B", "94 层，全部为全注意力", ["F"] * 8, ""),
    ("Qwen3-Next / Qwen3.5", "每 4 层：3 层 Gated DeltaNet + 1 层门控全注意力", ["L", "L", "L", "F"] * 2, ""),
    ("Qwen3.8 / Qwen4", "每 4 层：3 层 Gated DeltaNet + 1 层 QSA 稀疏注意力", ["L", "L", "L", "S"] * 2, "另加：第 2 层的 n-gram 查表嵌入；4 路门控残差（GR）"),
]
kind = {"F": ("s2", "全"), "L": ("s3", "线性"), "S": ("s1", "稀疏")}
y = 22
for name, desc, cells, extra in rows:
    f.text(20, y + 12, name, "lab")
    f.text(20, y + 30, desc, "lab2")
    for j, c in enumerate(cells):
        k, t = kind[c]
        f.box(330 + j * 46, y, 40, 34, t, k, cls="lab2", rx=5)
    f.text(330 + 8 * 46 + 6, y + 22, "…", "lab2")
    if extra:
        f.text(20, y + 50, extra, "lab2")
    y += 92
f.box(20, 292, 14, 14, "", "s2", rx=3); f.text(40, 304, "全注意力（复杂度 O(n²)）", "lab2")
f.box(230, 292, 14, 14, "", "s3", rx=3); f.text(250, 304, "线性注意力（固定大小状态）", "lab2")
f.box(440, 292, 14, 14, "", "s1", rx=3); f.text(460, 304, "稀疏注意力（只读选中的块）", "lab2")
f.save(out("qwen-layout"))

# ---- Kimi chapter: QK-Clip ----
f = Fig(720, 230, "QK-Clip：只缩放 logit 超过阈值的注意力头")
f.box(20, 70, 150, 60, "每个头的最大 logit", "soft", sub="S = max q·k / √d")
f.arrow(170, 100, 220, 100)
f.box(220, 70, 120, 60, "S > τ ？", "plain", sub="τ = 100")
f.arrow(340, 90, 400, 50); f.text(352, 62, "是", "lab2")
f.arrow(340, 110, 400, 160); f.text(352, 150, "否", "lab2")
f.box(400, 20, 300, 60, "γ = τ / S，W_q 和 W_k 各乘 √γ", "s2", sub="只改这个头的权重，logit 回到 τ")
f.box(400, 130, 300, 60, "不做任何改动", "soft", sub="大多数头、训练后期的所有头")
f.text(20, 215, "在优化器更新之后执行，不改梯度和优化器状态。K2 训练 15.5T token 全程没有 loss spike。", "lab2")
f.save(out("kimi-qkclip"))

# ---- GLM chapter: GLM-5 asynchronous agent RL ----
f = Fig(720, 250, "GLM-5 的异步 Agent RL")
f.box(20, 30, 170, 190, "", "soft")
f.text(105, 52, "环境（1 万+ 个 SWE 仓库等）", "lab2", "middle")
for i in range(4):
    f.box(40, 66 + i * 36, 130, 28, f"Agent 任务 {i+1}", "plain", cls="lab2", rx=5)
f.box(250, 70, 170, 110, "Rollout 编排器", "s1", sub="1000+ 条轨迹并发")
f.text(335, 160, "token 进、token 出网关", "lab2", "middle")
f.box(490, 30, 210, 70, "推理引擎", "s3", sub="用稍旧的权重生成")
f.box(490, 150, 210, 70, "训练器", "s2", sub="双边重要性采样 + 丢弃过旧样本")
f.arrow(190, 125, 250, 125); f.arrow(250, 112, 190, 112)
f.arrow(420, 100, 490, 70); f.arrow(420, 150, 490, 180)
f.arrow(595, 150, 595, 100, dash=True)
f.text(605, 130, "异步同步权重", "lab2")
f.text(20, 242, "生成和训练互不等待：长轨迹不再拖住整个 batch，代价是样本略为 off-policy，需要修正。", "lab2")
f.save(out("glm-asyncrl"))

# ---- MiniMax chapter: attention choices ----
f = Fig(720, 220, "MiniMax 注意力路线的三次转向")
steps = [
    ("Text-01 / M1", "2025.01–06", "7 层线性 + 1 层 softmax", "s3"),
    ("M2", "2025.10", "全注意力（GQA）", "s2"),
    ("M3", "2026.06", "MSA 块稀疏注意力", "s1"),
    ("M4", "2026.12", "MSA2 稀疏注意力", "s1"),
]
for i, (n, d, t, k) in enumerate(steps):
    x = 20 + i * 175
    f.box(x, 50, 155, 80, n, k, sub=t)
    f.text(x + 77, 40, d, "tick", "middle")
    if i: f.arrow(x - 20, 90, x, 90)
f.text(20, 160, "线性 → 全：小规模指标看不出多跳推理的差距；低精度状态、前缀缓存、投机解码等基础设施不成熟。", "lab2")
f.text(20, 182, "全 → 稀疏：1M 上下文下全注意力太贵；稀疏注意力读的仍是原始 KV，检索能力保得住。", "lab2")
f.text(20, 204, "每次转向都伴随规模扩大：456B → 230B → 428B → 2.74T 总参数。", "lab2")
f.save(out("minimax-attn"))

# ---- outro: attention routes of the latest flagships ----
f = Fig(720, 262, "各家最新旗舰的注意力组合")
cols = [("负责精确选取历史的层", 250), ("负责廉价覆盖全文的层", 520)]
for t, x in cols:
    f.text(x, 22, t, "lab", "middle")
rows = [
    ("DeepSeek-V4.1-Flash", "CSA2（压缩后稀疏选择）", "HCA（重度压缩后全看）", "s1", "s1"),
    ("Qwen4", "QSA 稀疏注意力", "Gated DeltaNet 线性", "s1", "s3"),
    ("Kimi K3", "Gated MLA 全注意力", "KDA 线性", "s2", "s3"),
    ("GLM-5.2", "DSA 稀疏注意力（全部层）", "—", "s1", "soft"),
    ("MiniMax M4", "MSA2 稀疏注意力（全部 68 层）", "—", "s1", "soft"),
]
for i, (n, a, b, ka, kb) in enumerate(rows):
    y = 36 + i * 40
    f.text(20, y + 22, n, "lab")
    f.box(150, y, 200, 32, a, ka, cls="lab2", rx=5)
    f.box(420, y, 200, 32, b, kb, cls="lab2", rx=5)
f.text(20, 254, "蓝：稀疏或压缩；橙：全注意力；绿：线性。共同点是不再让每层都对全部历史做稠密注意力。", "lab2")
f.save(out("labs-routes"))
