"""Figures for chapter 29 (DeepSeek-V2)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

# --- MLA data flow (DeepSeek-V2 §2.1, dims from §3.1.2) ---
f = Fig(720, 330, "MLA 的数据流：查询、压缩的 KV 潜在向量和解耦的 RoPE 键三条路径，橙色框为推理时缓存的内容")
f.box(14, 140, 70, 46, "h_t", "plain", sub="5120 维")
rows = {"q": 40, "kv": 140, "r": 250}
# query path
f.box(130, rows["q"], 92, 46, "W^DQ", "soft")
f.box(262, rows["q"], 92, 46, "c^Q", "s1", sub="1536 维")
f.box(400, rows["q"] - 18, 120, 38, "q^C：128 头 × 128", "soft", cls="lab2")
f.box(400, rows["q"] + 28, 120, 38, "q^R：128 头 × 64", "soft", cls="lab2")
# kv latent path
f.box(130, rows["kv"], 92, 46, "W^DKV", "soft")
f.box(262, rows["kv"], 92, 46, "c^KV", "s2", sub="512 维，缓存")
f.box(400, rows["kv"] - 18, 120, 38, "k^C：128 头 × 128", "soft", cls="lab2")
f.box(400, rows["kv"] + 28, 120, 38, "v^C：128 头 × 128", "soft", cls="lab2")
# decoupled rope key
f.box(130, rows["r"], 92, 46, "W^KR + RoPE", "soft", cls="lab2")
f.box(262, rows["r"], 92, 46, "k^R", "s2", sub="64 维，缓存")
# attention
f.box(572, 110, 140, 106, "注意力", "s3")
f.text(642, 188, "q = [q^C ; q^R]", "lab2", "middle")
f.text(642, 205, "k = [k^C ; k^R]，v = v^C", "lab2", "middle")
# arrows
f.arrow(84, 163, 130, rows["q"] + 23)
f.arrow(84, 163, 130, rows["kv"] + 23)
f.arrow(84, 163, 130, rows["r"] + 23)
f.arrow(222, rows["q"] + 23, 262, rows["q"] + 23)
f.arrow(222, rows["kv"] + 23, 262, rows["kv"] + 23)
f.arrow(222, rows["r"] + 23, 262, rows["r"] + 23)
f.arrow(354, rows["q"] + 23, 400, rows["q"] + 1)
f.arrow(354, rows["q"] + 23, 400, rows["q"] + 47)
f.arrow(354, rows["kv"] + 23, 400, rows["kv"] + 1)
f.arrow(354, rows["kv"] + 23, 400, rows["kv"] + 47)
f.arrow(520, rows["q"] + 24, 572, 132)
f.arrow(520, rows["kv"] + 24, 572, 163)
f.arrow(354, rows["r"] + 23, 572, 200)
f.text(372, 318, "推理时：W^UK 吸收进查询一侧，W^UV 吸收进输出投影 W^O，k^C、v^C 不必显式算出", "lab2", "middle")
f.save(os.path.join(here, "ch29-mla.svg"))

# --- KV cache per token (elements and bytes), DeepSeek 67B vs V2 ---
f = Fig(720, 250, "每个 token 的 KV cache：DeepSeek 67B 与 DeepSeek-V2 的对比")
ax = f.axes(x0=230, x1=640, y0=20, y1=200, xlim=(0, 400), ylim=(0, 4))
rows = [("67B：GQA，BF16", 389.1, "s1"),
        ("V2：MLA，BF16", 69.1, "s2"),
        ("V2：MLA，平均 6 bit", 25.9, "s2")]
ax.grid(xticks=[0, 100, 200, 300, 400], xfmt=lambda x: f"{x}", xlabel="每个 token 的 KV cache（KB）")
for i, (name, kb, cls) in enumerate(rows):
    y = 3.4 - i * 1.15
    f.raw(f'<rect class="{cls}f" x="{ax.X(0):.1f}" y="{ax.Y(y)-14:.1f}" width="{ax.X(kb)-ax.X(0):.1f}" height="28" rx="3"/>')
    f.text(ax.X(0) - 10, ax.Y(y) + 4, name, "axl", "end")
    f.text(ax.X(kb) + 8, ax.Y(y) + 4, f"{kb:.0f} KB", "lab3")
f.save(os.path.join(here, "ch29-kv.svg"))
