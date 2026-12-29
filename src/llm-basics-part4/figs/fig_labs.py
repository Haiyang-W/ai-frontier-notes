"""Figures for the Kimi, GLM, Qwen and MiniMax chapters of Part 4 (and its intro / outro)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)
out = lambda n: os.path.join(here, n + ".svg")

# ---- Part 5 intro: timeline of seven labs (month of first public report / release) ----
lanes = [
    ("DeepSeek", "#4d6bfe", [("67B", 2401), ("V2", 2405), ("V3", 2412), ("R1", 2501), ("V3.1", 2508), ("V3.2", 2512), ("V4", 2604), ("V4.1", 2609)]),
    ("Kimi", "#d9661a", [("k1.5", 2501), ("Moonlight", 2502), ("K2", 2507), ("Linear", 2510), ("K2 Thinking", 2511), ("K2.5", 2601), ("K2.6", 2604), ("K3", 2607), ("K3.1", 2610)]),
    ("GLM", "#2a9460", [("GLM-4.5", 2507), ("GLM-5", 2602), ("5.1", 2604), ("5.2", 2606), ("5.3", 2608), ("5.4", 2611)]),
    ("Qwen", "#8b63d1", [("Qwen2", 2406), ("2.5", 2409), ("Qwen3", 2504), ("3-Next", 2509), ("3.5", 2602), ("3.8", 2608), ("Qwen4", 2611)]),
    ("MiniMax", "#d6457a", [("Text-01", 2501), ("M1", 2506), ("M2", 2510), ("M2.5", 2602), ("M3", 2606), ("M4", 2612)]),
    ("MiMo", "#b98200", [("MiMo-7B", 2504), ("V2-Flash", 2512), ("V2-Pro", 2603), ("V2.5", 2604), ("V2.6", 2609)]),
    ("StepFun", "#23879d", [("Step 3", 2507), ("3.5 Flash", 2602), ("3.7 Flash", 2605), ("5 Preview", 2609), ("Step 5", 2612)]),
]
def mo(ym):
    y, m = divmod(ym, 100)
    return (y - 24) * 12 + m - 1  # months since 2024-01
X0, X1 = 100, 696
X = lambda ym: X0 + mo(ym) / 35 * (X1 - X0)
top, lh = 22, 50
f = Fig(720, top + lh * len(lanes) + 26, "七家中国大模型团队的发布时间线")
for y in (2025, 2026):
    x = X((y - 2000) * 100 + 1)
    f.raw(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{top-6}" y2="{top+lh*len(lanes)}"/>')
    f.text(x, top + lh * len(lanes) + 16, str(y), "tick", "middle")
f.text(X0, top + lh * len(lanes) + 16, "2024", "tick", "middle")
for i, (name, c, pts) in enumerate(lanes):
    y = top + i * lh + 24
    f.text(X0 - 22, y + 4, name, "lab", "end")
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
    ("Qwen3-Next 至 Qwen3.8-Max", "每 4 层：3 层 Gated DeltaNet + 1 层门控全注意力", ["L", "L", "L", "F"] * 2, ""),
    ("Qwen3.8-Flash-Next、Qwen4", "每 4 层：3 层 Gated DeltaNet + 1 层 QSA 稀疏注意力", ["L", "L", "L", "S"] * 2, "另加：第 2 层的 n-gram 查表嵌入；4 通道门控残差（GR）"),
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
f = Fig(720, 236, "GLM-5 的异步 Agent RL")
f.box(20, 30, 170, 190, "", "soft")
f.text(105, 52, "沙箱环境", "lab2", "middle")
for i in range(4):
    f.box(40, 66 + i * 36, 130, 28, f"Agent 任务 {i+1}", "plain", cls="lab2", rx=5)
f.box(250, 70, 170, 110, "Rollout 编排器", "s1", sub="同时管理上千条轨迹")
f.text(335, 160, "网关全程只传 token id", "lab2", "middle")
f.box(490, 30, 210, 70, "生成端", "s3", sub="用略旧的权重生成轨迹")
f.box(490, 150, 210, 70, "训练端", "s2", sub="屏蔽偏差大的 token，丢弃过旧样本")
f.arrow(190, 125, 250, 125); f.arrow(250, 112, 190, 112)
f.arrow(420, 100, 490, 70); f.arrow(420, 150, 490, 180)
f.arrow(595, 150, 595, 100, dash=True)
f.text(605, 130, "定期同步权重", "lab2")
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
f.text(20, 160, "第一次，线性 → 全：标准基准上持平，放大后多跳推理和长上下文检索变差；缓存、投机解码等配套也不成熟。", "lab2")
f.text(20, 182, "第二次，全 → 稀疏：1M 上下文下全注意力太贵；稀疏注意力读的仍是原始 KV，可以沿用已有的缓存和推理系统。", "lab2")
f.text(20, 204, "第三次，稀疏 → 共享 KV 的稀疏：计算量降下来以后，HBM 的容量和带宽成了新的上限。", "lab2")
f.save(out("minimax-attn"))

# ---- outro: attention routes of the latest flagships ----
groups = [
    ("几乎每一层都用稀疏注意力", [
        ("DeepSeek-V4.1-Flash", "552B，激活 8–16B", "SSSSSSSS", "CSA2，每次读 512 个条目", "另有 mHC、Engram 查表"),
        ("GLM-5.4", "744B，激活 40B", "SSSSSSSS", "DSA，每次读 2048 个 token", "中间 28 层执行两遍"),
        ("MiniMax M4", "2.74T，激活 66B", "SSSSSSSS", "MSA2，每次读 2048 个 token", "K 和 V 合成一个向量"),
    ]),
    ("四分之三的层用线性注意力", [
        ("Qwen4-Max", "2.4T，激活 71B", "LLLSLLLS", "GDN + QSA，读 2048 个 token", "另有门控残差、n-gram 查表"),
        ("GLM-5.3-Flash", "320B，激活 18B", "LLLSLLLS", "KDA + DSA，读 2048 个 token", "另有 mHC"),
        ("Kimi K3", "2.78T，激活 104B", "LLLFLLLF", "KDA + MLA，读全部历史", "另有注意力残差"),
    ]),
    ("七分之六的层用滑动窗口", [
        ("MiMo-V2.6-Pro", "1.02T，激活 42B", "WWWFWWWW", "窗口 128 + GQA，读全部历史", "每个头另有一个偏置"),
    ]),
]
kind = {"F": ("s2", "全"), "L": ("s3", "线性"), "S": ("s1", "稀疏"), "W": ("soft", "窗口")}
f = Fig(720, 500, "六家最新模型的注意力层组合，每个模型画 8 层")
y = 20
for g, rows in groups:
    f.text(20, y, g, "lab2")
    y += 10
    for n, size, cells, note, extra in rows:
        f.text(20, y + 18, n, "lab")
        f.text(20, y + 35, size, "tick")
        for j, c in enumerate(cells):
            k, tx = kind[c]
            f.box(176 + j * 39, y + 6, 35, 30, tx, k, cls="lab2", rx=5)
        f.text(502, y + 18, note, "lab2")
        f.text(502, y + 35, extra, "tick")
        y += 48
    y += 26
for x, yy, k, tx in ((20, 454, "s1", "稀疏注意力：只读索引器选中的部分"), (330, 454, "s3", "线性注意力：历史压成固定大小的状态"), (20, 478, "soft", "滑动窗口：只看最近一段，更早的不看也不存"), (330, 478, "s2", "全注意力：读全部历史")):
    f.box(x, yy, 14, 14, "", k, rx=3); f.text(x + 20, yy + 12, tx, "lab2")
f.save(out("labs-routes"))
