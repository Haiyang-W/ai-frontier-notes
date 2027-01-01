<div align="center">

<img src="assets/banner.webp" width="100%" alt="攀登 AGI：山脚摆着翻开的书和一摞书，背书包的学习者抱着书，沿山路走向插着 AGI 路牌的山顶" />

<h1>AI Frontier Notes</h1>

<p><em>AI for Good，让我们一起和 AI 变得更强。</em></p>

<p>
  <a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/"><strong>LLM 基础</strong></a> &nbsp;|&nbsp;
  <a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/"><strong>机器学习的数学</strong></a> &nbsp;|&nbsp;
  <a href="https://haiyang-w.github.io/"><strong>个人主页</strong></a> &nbsp;|&nbsp;
  <a href="https://github.com/Haiyang-W"><strong>GitHub</strong></a>
</p>

</div>

> 梁漱溟在《中国文化要义》中谈人生的意义，大体有两条路：一条从个人欲望的满足中寻找；另一条从人与人的情感、责任和义务中寻找，爱护家人、帮助他人、为社会奋斗，都在其中。书中没有断言哪一条才对，但认为后者更能承载人生，给人的精神寄托也更深厚、更持久。
>
> 知识也是这样：学会了，是自己的收获；分享出去，便与他人有了联系。本博客致力于 AI 时代的知识分享，与诸君共勉。

## News

<table>
<tr><th align="left" width="120">日期</th><th align="left" width="720">内容</th></tr>
<tr><td nowrap>2027-01-01</td><td>修订 LLM 基础：强化学习一章拆为 <a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-15">RL 基础与偏好对齐</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-rrl">Reasoning RL</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-arl">Agentic RL</a> 三章并重写，更新 <a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-16">On-Policy 蒸馏</a>和第三部分其余六章；新增 <a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#s-env">Agent 环境与任务构造</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#s-hack">reward hacking</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#s-rlcost">RL 的规模与成本</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#s-case">DeepSeek 与 MiMo 的后训练链路对照</a>等小节</td></tr>
<tr><td nowrap>2026-12-30</td><td>修订 LLM 基础：重写 <a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-3">Transformer 结构</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-4">MoE</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-8">Scaling</a> 和<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-5">模型配置</a>四章，更新 <a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-2">Tokenizer</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-6">训练目标</a>和<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-7">解码</a>三章；新增<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#s-stab">训练稳定性</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#s-25c">多 token 预测</a>和 <a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#s-v34">DeepSeek-V3 到 V4 的案例</a></td></tr>
<tr><td nowrap>2026-12-29</td><td>新增技术报告解读：<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-33">小米 MiMo</a>，并修订了第五部分的其余各章</td></tr>
<tr><td nowrap>2026-12-29</td><td>更新 LLM 基础：新增 <a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-pt">PyTorch 与反向传播</a></td></tr>
<tr><td nowrap>2026-12-26</td><td>更新前沿热点解读：<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-sci">ASI for Sci-Tech</a>（未完成）</td></tr>
<tr><td nowrap>2026-12-25</td><td>更新前沿热点解读：<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-rsi">递归自我改进（RSI）</a></td></tr>
<tr><td nowrap>2026-12-23</td><td>更新 12 月份前沿热点解读：<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ada">GPT-Ada 与 Voyager</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-cu">Skydive</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-vc">Visual Coding</a></td></tr>
<tr><td nowrap>2026-12-14</td><td>更新技术报告解读：<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-27">DeepSeek</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-29">Kimi</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-30">GLM</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-31">Qwen</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-32">MiniMax</a> 五家的技术报告</td></tr>
<tr><td nowrap>2026-12-10</td><td>发布 <a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/">LLM 基础</a>：<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#part-1">模型与架构基础</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#part-2">数据与训练基础</a>、<a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#part-3">Infra 基础</a></td></tr>
<tr><td nowrap>2026-12-10</td><td>发布 <a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/">机器学习的数学</a>：《Mathematics for Machine Learning》学习笔记，共 12 章</td></tr>
</table>

## 目录

### [LLM 基础](https://haiyang-w.github.io/ai-frontier-notes/llm-basics/)

系统梳理大模型的架构、训练与 Infra，并解读技术报告、代码仓和前沿热点。

<table>
<tr>
<td width="280" valign="top">
<p><sub>第一部分</sub><br />
<strong><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#part-5">前沿热点解读</a></strong></p>
<ul>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ada">GPT-Ada 与 Voyager</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-cu">Skydive：实时操作电脑</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-rsi">RSI：递归自我改进</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-vc">Visual Coding</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-sci">ASI for Sci-Tech（未完成）</a></li>
</ul>
</td>
<td width="280" valign="top">
<p><sub>第二部分</sub><br />
<strong><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#part-1">模型与架构基础</a></strong></p>
<ol>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-2">Tokenizer：文本变数字</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-3">Transformer 结构</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-4">MoE：混合专家</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-6">自回归的训练目标与损失</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-7">解码与采样</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-8">Scaling 与能力</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-5">模型谱系</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-pt">PyTorch 与反向传播</a></li>
</ol>
</td>
<td width="280" valign="top">
<p><sub>第三部分</sub><br />
<strong><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#part-2">数据与训练基础</a></strong></p>
<ol>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-9">训练流程总览</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-10">预训练数据</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-11">预训练配方</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-12">数值精度与训练稳定性</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-13">Mid-training 与长上下文</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-14">SFT 与参数高效微调</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-15">RL 基础与偏好对齐</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-rrl">Reasoning RL</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-arl">Agentic RL</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-16">On-Policy 蒸馏</a></li>
</ol>
</td>
</tr>
<tr></tr>
<tr>
<td width="280" valign="top">
<p><sub>第四部分</sub><br />
<strong><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#part-3">Infra 基础</a></strong></p>
<ol>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-18">GPU 与性能模型</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-18a">算子与 kernel</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-18b">注意力的计算</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-20">训练显存</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-19">通信</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-21">并行训练</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-22">推理基础与 KV cache</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-23">推理加速</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-24">大规模推理部署</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-25">vLLM 原理与实现</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-sglang">SGLang 原理与实现</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-26">RL 训练系统</a></li>
</ol>
</td>
<td width="280" valign="top">
<p><sub>第五部分</sub><br />
<strong><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#part-4">技术报告解读</a></strong></p>
<ol>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-27">DeepSeek 技术报告</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-28">DeepSeek 论文</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-29">Kimi 技术报告</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-30">GLM 技术报告</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-31">Qwen 技术报告</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-32">MiniMax 技术报告</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-ds-33">MiMo 技术报告</a></li>
</ol>
</td>
<td width="280" valign="top">
<p><sub>第六部分</sub><br />
<strong><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#part-6">代码仓解读</a></strong></p>
<ol>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-cr-33">Megatron-LM：预训练</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-cr-34">verl：RL 训练框架</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/llm-basics/#sec-cr-35">uni-agent：Agent 训练</a></li>
</ol>
</td>
</tr>
</table>

### [机器学习的数学](https://haiyang-w.github.io/ai-frontier-notes/mml-notes/)

逐章精读《Mathematics for Machine Learning》，从线性方程组走到支持向量机。每个概念从直观含义和具体算例讲起，再给出正式定义与计算方法。

<table>
<tr>
<td width="420" valign="top">
<p><sub>第一部分</sub><br />
<strong>数学基础</strong></p>
<ol>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#p01">引言</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-1">线性代数</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-2">解析几何</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-3">矩阵分解</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-4">向量微积分</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-5">概率与分布</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-6">连续优化</a></li>
</ol>
</td>
<td width="420" valign="top">
<p><sub>第二部分</sub><br />
<strong>机器学习</strong></p>
<ol start="8">
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-7">模型与数据</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-8">线性回归</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-9">主成分分析</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-10">高斯混合模型</a></li>
<li><a href="https://haiyang-w.github.io/ai-frontier-notes/mml-notes/#chap-11">支持向量机</a></li>
</ol>
</td>
</tr>
</table>

## 引用

如果这些内容对你的工作有帮助，可以这样引用：

```bibtex
@misc{wang2026llmbasics,
  title  = {LLM 基础},
  author = {Wang, Haiyang},
  year   = {2026},
  month  = {Dec},
  url    = {https://haiyang-w.github.io/ai-frontier-notes/llm-basics/}
}
```
