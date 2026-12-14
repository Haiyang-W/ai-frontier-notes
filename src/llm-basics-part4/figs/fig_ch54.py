"""Figure for chapter 54 (DSec)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../scripts"))
from svgfig import Fig
here = os.path.dirname(__file__)

f = Fig(720, 270, "DSec 的分层环境：独立发布的只读层叠加私有可写层，按需从 3FS 读取")
layers = [("私有可写层（沙箱内的修改，留在本地）", "s2"), ("工具包层（执行框架、工具）", "s1"), ("任务工作区层（代码仓库、依赖）", "s1"), ("基础系统层", "s1")]
for i, (t, c) in enumerate(layers):
    f.box(30, 30 + i * 50, 360, 40, t, c, cls="lab2")
f.text(210, 240, "overlayfs 合并成一个目录树", "lab2", "middle")
f.box(460, 50, 240, 70, "", "soft")
f.text(580, 78, "3FS：EROFS 只读镜像", "lab", "middle")
f.text(580, 102, "内容按需成块读取", "lab2", "middle")
f.box(460, 160, 240, 50, "本地：元数据", "soft", cls="lab2")
for i in range(1, 4):
    f.arrow(460, 90, 390, 50 + i * 50, dash=True)
f.text(580, 236, "工具升级只需替换工具层", "lab2", "middle")
f.save(os.path.join(here, "ch54-layers.svg"))
