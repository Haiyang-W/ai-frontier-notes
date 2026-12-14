"""Figure for chapter 51 (Fire-Flyer AI-HPC)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 280, "HFReduce：梯度拷到主机内存，CPU 归约，节点间双二叉树 allreduce，再拷回 GPU")
f.box(20, 30, 300, 230, "", "plain")
f.text(170, 52, "一个节点（8 × PCIe A100）", "lab", "middle")
for i in range(8):
    f.box(36 + (i % 4) * 70, 66 + (i // 4) * 46, 60, 34, f"GPU{i}", "s1", cls="lab2")
f.box(60, 180, 220, 40, "主机内存 + CPU SIMD 归约", "s2", cls="lab2")
f.arrow(170, 150, 170, 180)
f.text(178, 168, "① 拷入（每份数据只过一次 PCIe）", "lab2")
f.box(400, 175, 120, 50, "IB 网卡 200 Gbps", "soft", cls="lab2")
f.arrow(280, 200, 400, 200)
f.text(340, 192, "②", "lab2", "middle")
f.box(570, 60, 130, 50, "其他节点", "soft", cls="lab2")
f.box(570, 175, 130, 50, "其他节点", "soft", cls="lab2")
f.arrow(520, 192, 570, 92); f.arrow(520, 200, 570, 200)
f.text(610, 150, "③ 双二叉树 allreduce", "lab2", "middle")
f.text(170, 248, "④ 结果拷回各 GPU", "lab2", "middle")
f.save(os.path.join(here, "ch51-hfreduce.svg"))
