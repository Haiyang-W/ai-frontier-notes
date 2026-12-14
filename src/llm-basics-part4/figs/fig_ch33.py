"""Figures for chapter 33 (DeepSeek-V3.1 / V3.2)."""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig

here = os.path.dirname(__file__)

# Per-token attention FLOPs when decoding at position L (book estimate).
# MLA in MQA (absorbed) mode: 128 heads, QK dim 512+64, V dim 512 -> 128*(576+512) MAC per key per layer.
# DSA indexer: 64 heads x 128 dims per key per layer; main attention over top-2048 keys. 61 layers.
LAYERS = 61
MLA = 128 * (576 + 512)
IDX = 64 * 128
K = 2048


def gflops(mac_per_layer):
    return 2 * mac_per_layer * LAYERS / 1e9


xs = [1024 * i for i in range(1, 129)]
dense = [(x, gflops(x * MLA)) for x in xs]
main = [(x, gflops(min(x, K) * MLA)) for x in xs]
idx = [(x, gflops(x * IDX)) for x in xs]
total = [(x, a[1] + b[1]) for x, a, b in zip(xs, main, idx)]
print("128K dense %.0f, DSA main %.1f, indexer %.1f, total %.1f GFLOPs" % (dense[-1][1], main[-1][1], idx[-1][1], total[-1][1]))

lg = lambda pts: [(x, math.log10(y)) for x, y in pts]
f = Fig(720, 320, "解码到第 L 个位置时每个 token 的注意力计算量：稠密 MLA 与 DSA（主注意力加索引器），对数纵轴，本书估算")
ax = f.axes(x0=96, x1=690, y0=20, y1=250, xlim=(0, 131072), ylim=(0, math.log10(4000)))
ax.grid(xticks=[0, 32768, 65536, 98304, 131072], yticks=[0, 1, 2, 3],
        xfmt=lambda x: f"{x // 1024}K", yfmt=lambda y: {0: "1", 1: "10", 2: "100", 3: "1000"}[y],
        xlabel="当前位置 L（token）", ylabel="GFLOPs / token（61 层）")
ax.line([(0, math.log10(74)), (131072, math.log10(74))], "s3", dash="5 4")
ax.text(12000, math.log10(74), "非注意力部分约 74", "lab2", "start", dy=-6)
ax.line(lg(dense), "s2")
ax.line(lg(total), "s1")
ax.line(lg(idx), "s1", dash="2 3")
ax.text(70000, math.log10(dense[68][1]), "稠密 MLA", "lab3", "start", dx=-60, dy=-10)
ax.text(60000, math.log10(total[58][1]), "DSA 合计", "lab3", "start", dy=-12)
ax.text(60000, math.log10(idx[58][1]), "其中索引器", "lab2", "start", dy=18)
ax.text(48000, math.log10(gflops(K * MLA)), "（主注意力只看 2048 个 token，固定约 35）", "lab2", "start", dy=46)
f.save(os.path.join(here, "ch33-dsa-cost.svg"))
