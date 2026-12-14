"""Figure for chapter 52 (DualPath)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 280, "DualPath：decode 节点经自己的存储网卡代读 KV，再经计算网络 RDMA 传给 prefill 节点")
f.box(270, 20, 180, 46, "3FS（KV cache）", "soft")
f.box(60, 170, 200, 80, "Prefill 节点", "s1")
f.box(460, 170, 200, 80, "Decode 节点", "s3")
f.text(160, 238, "存储网卡：原先被打满", "lab2", "middle")
f.text(560, 238, "存储网卡：原先闲置", "lab2", "middle")
f.arrow(300, 66, 170, 170, color="var(--s1)")
f.text(190, 110, "原路径：直接读", "lab2", "middle")
f.arrow(420, 66, 550, 170, color="var(--s3)")
f.text(540, 110, "新路径：代读", "lab2", "middle")
f.arrow(460, 200, 260, 200, color="var(--s2)")
f.text(360, 190, "计算网络 RDMA，逐层传", "lab2", "middle")
f.text(360, 274, "调度器为每个请求选择读取队列较短的一侧", "lab2", "middle")
f.save(os.path.join(here, "ch52-dualpath.svg"))
