# SW-SRC：面向选择性语音识别与口语理解的语料级错误率有限样本认证

<p align="center"><a href="README.md">English</a> | <b>中文</b></p>

本仓库包含论文 **SW-SRC: Certifying Corpus-Level Error Rates for Selective Speech Recognition and Understanding**（*Size-Weighted Fractional Selective Risk Control*，面向选择性 ASR 与级联 SLU 的长度加权分式选择性风险控制）的核心算法源码、实验复现脚本以及全部 LLM-SLU Prompt 规范。

---

## 问题动机与方法概览

<p align="center">
  <img src="assets/fig1_motivation.png" alt="Figure 1: ASR 幻觉循环与风险失配" width="460"/>
</p>

> **图 1（问题动机：ASR 幻觉循环与代理风险失配）。** 在一条 8 词长的 LibriSpeech 语音（15 dB）上，Whisper-tiny.en 仅产生两处替换错误（$D=2$），而 Whisper-base.en 陷入重复幻觉循环（$D=110$），真实错误率 $D/N$ 达到 $[0,1]$ 截断损失的 **$13.8\times$**。Clipped CRC 与 $\mathrm{uWER}_{\mathrm{clip}}$ 会掩盖此类插入爆发并忽略参考词数加权，从而存在违背 $\mathrm{cWER}\le\alpha$ 目标的风险。**SW-SRC** 通过可观测长度门控 $H \le H_{\max}$ 避免截断，并结合 Betting-FST 在 $1-\delta$ 置信度下直接认证语料级 $\mathrm{cWER}$。

自动语音识别（ASR）的标准评估指标是**语料级词错误率（Corpus WER, $\mathrm{cWER}$）**：

$$\mathrm{cWER}(A) = \frac{\mathbb{E}[D\,A(X)]}{\mathbb{E}[N\,A(X)]},$$

其中 $N \ge 1$ 为参考词数，$D \ge 0$ 为单位代价 Levenshtein 编辑距离，$A(X)\in[0,1]$ 为选择性接受规则（接受或拒识转人工/澄清）。然而，现有的无分布选择性风险控制方法（如 CRC、LTT、SGR）校准的往往是句均 WER（$\mathrm{uWER}$）、$[0,1]$ 截断代理或无条件风险，无法直接保证条件 $\mathrm{cWER} \le \alpha$。

### 整体框架

<p align="center">
  <img src="assets/fig2_architecture.png" alt="Figure 2: SW-SRC 整体框架图" width="96%"/>
</p>

> **图 2（SW-SRC 校准与级联路由框架）。** 给定冻结的 ASR 模型（Whisper / Wav2Vec2）输出，SW-SRC 首先通过可观测假设长度门控 $H(X)\le H_{\max}$（在不做 $[0,1]$ 截断的前提下严格界定 $D\le D_{\mathrm{cap}}$）。在拟合集 $\mathcal{D}_{\mathrm{fit}}$ 上训练比率打分器 $\hat{\rho}(v)=\hat{D}(v)/\hat{N}(v)$ 并锚定阈值网格 $\Lambda_{\mathrm{FST}}=(\lambda_1>\dots>\lambda_M)$；随后在独立校准集 $\mathcal{D}_{\mathrm{cal}}$ 上沿网格顺序执行可预测 Kelly 博弈序贯检验（检验 $\mathrm{cWER}\le\alpha$）与精确 Clopper–Pearson 检验（检验 $\mathrm{SLU}_{\mathrm{err}}\le\beta$），并在**共享 $\delta$ 的交并检验（Shared-$\delta$ IUT）**下于首次检验失败处停止并返回最终阈值 $\hat{\lambda}$。推理时，通过阈值 $A_{\hat{\lambda}}(X)$ 的语音进入下游 SLU，被拒识语音则转交人工复核或交互澄清。

**SW-SRC** 通过四项核心设计解决这一失配问题：

1. **代理失配的精确刻画（Proposition 1）**：证明精确协方差恒等式 $\mathrm{cWER}(A) - \mathrm{uWER}(A) = \mathrm{Cov}(N, D/N \mid A=1)/\mathbb{E}[N \mid A=1]$，并给出构造性反例，说明句均代理、$[0,1]$ 截断（掩盖 $D>N$ 的插入幻觉循环）以及无条件控制都会在拒识场景下违背条件 $\mathrm{cWER}$ 目标或严重浪费可接受词量。
2. **总体最优选择规则（Theorem 1）**：证明在 $\mathrm{cWER}(A) \le \alpha$ 约束下最大化接受参考词量的总体最优规则是对条件编辑-词数比 $\rho(v)=\mathbb{E}[D\mid V=v]/\mathbb{E}[N\mid V=v]$ 设阈值（同时实证消融表明，实际收益主要来自博弈序贯检验与共享 $\delta$ 的交并检验，而非 $\hat\rho$ 相比 $\hat u$ 的打分差异）。
3. **可观测长度门控 + 可预测博弈序贯检验（Theorem 2）**：通过对假设词数施加可观测门控 $H(X)\le H_{\max}$，在无需 $[0,1]$ 截断的情况下严格界定 $D \le D_{\mathrm{cap}} = \max(N_{\max}, H_{\max})$；结合 Dinkelbach 残差 $Z_i(\lambda;\alpha)=(D_i-\alpha N_i)A_\lambda(X_i)$、基于 $\mathcal{D}_{\mathrm{fit}}$ 的锚定阈值网格与可预测 Kelly 博弈鞅固定序列检验（Betting-FST），在不依赖单调性假设且不引入 $\log M$ Bonferroni 惩罚的前提下实现有限样本 $\mathrm{cWER}$ 认证。
4. **级联 ASR–SLU 联合认证（Shared-$\delta$ IUT）**：将 Betting-FST（控制 $\mathrm{cWER}\le \alpha_{\mathrm{WER}}$）与精确 Clopper–Pearson 检验（控制 $\mathrm{SLU\text{-}err}\le \alpha_{\mathrm{SLU}}$）通过共享 $\delta$ 的交并检验（IUT）结合，避免保守 $\delta/2$ 拆分带来的锚点偏移坍塌。

---

## 核心实验结果一览

| 实验基准 / 审计维度 | 关键结论 |
|---|---|
| **合成 Monte Carlo 验证**（分段 Gauss–Legendre 精确数值积分，5,000 次独立重复，$\alpha=0.10, \delta=0.05$） | **SW-SRC** 实现 **$75.9\%$ 词覆盖率** 且违约率仅 **$0.0030$**；同条件下 Hoeffding 与 Maurer–Pontil 区间界坍塌至 **$0.0\%$**，Clipped CRC 违约率 **$1.0000$**，Plug-In 违约率 **$0.5072$**（同门控 **$0.5060$**），渐近 Studentized+FST 违约率 **$0.0682 > \delta$**。 |
| **加噪与全量 LibriSpeech**（Whisper 系列 + Wav2Vec2） | 在所有激活的 Whisper 单元上均满足 $\mathrm{cWER}\le\alpha$（如 Whisper-small.en 在 $\alpha=0.10$ 达到 **$91.1\%$ 词覆盖率、$8.37\%$ $\mathrm{cWER}$**；Whisper-medium 在 $\alpha=0.05, n_{\mathrm{cal}}=4{,}257$ 达到 **$95.0\%$ 覆盖率**，而 Maurer–Pontil 保持 $0\%$）。 |
| **600 / 900 说话人聚类规模扩展**（LibriSpeech） | 说话人聚类 Betting-FST 在 $\alpha\in\{0.08, 0.10\}$ 下实现 **$70$ 次零违约有效挽救（binding rescues）**，全部 **$960$ 个测试单元 0 违约**。 |
| **MINDS-14（英语 + `de/fr/es/zh-CN`）与 7 款托管 LLM-SLU** | 共享 $\delta$ IUT 消除 Whisper-large-v3 + Seed-2.1-Lite 上 $\delta/2$ 拆分的覆盖坍塌（恢复 **$71.3\%$ 词覆盖率**，**$0/13$ 激活违约**），在 Whisper-tiny.en 上较同覆盖率 ASR-Only 降低意图错误率 **$1.74$ pp**（$p=0.0018$）；扩展至 **5 大家族 7 款托管大模型（`126` 个单元）** 后，前沿模型（如 `GPT-6.2-Astra` 在 `42.9%` cWER 的 Wav2Vec2-large 上仍达 `98.23%` 意图准确率）使仅控意图的 `SGR` 联合违约激增 **$4.5\times$**（`9/18` 对比 `2/18`），而 **SW-SRC** 全程保持 **`0/41` 零违约**。 |
| **真实 SLURP 级联 SLU**（128 基线单元与 7 模型跨代审计） | 基线实现 **$28$ 次有效挽救**（10 次重划分共 **$351$ 次**，等量匹配降低 SLU 错误率 **$6.97$ pp**，$p=0.0010$）。扩展至 **7 款零样本路由器**（`DS-V4.1-Flash`、`Seed-2.1-Lite`、`Seed-2.2-Turbo`、`GLM-5.4`、`Kimi-K3.1-Pro`、`GPT-6.2-Sol`、`GPT-6.2-Astra`）后，零样本场景准确率提升至 **`83.60%`**，实现 **`51` 次主划分（`602` 次重划分）有效挽救**（合并等量匹配 $\Delta=-5.57$ pp），主划分 SLU 违约从 **`9/12` 单调降至 `0/9`**（WER 违约 **`0/80`**），同时 10 次重划分审计（重尾说话人 `ME-144` 落入测试集时违约 `85/316`，未落入时仅 `27/448`）进一步验证了说话人可交换性边界。 |
| **房间混响鲁棒性审计**（$T_{60}\in[0.0,0.9]\,\mathrm{s}$） | 混合 $T_{60}$ 校准下 Betting-FST 在 **$9/9$ 激活目标 0 违约**；在冻结 $\alpha=0.08$ 阈值测试中，Whisper-large-v3 于 $T_{60}=0.9\,\mathrm{s}$ 仅下降 **$0.28$ pp** 覆盖率，而 Wav2Vec2-large 骤降 **$53.75$ pp**。 |

---

## 目录结构

```text
SW-SRC/
├── README.md                              # 英文主说明
├── README_CN.md                           # 中文说明（本文件）
├── requirements.txt                       # Python 依赖列表
├── assets/
│   ├── fig1_motivation.png                # 图 1：ASR 幻觉循环与代理风险失配
│   └── fig2_architecture.png              # 图 2：SW-SRC 校准与共享-delta IUT 路由框架
├── prompts/
│   ├── PROMPTS.md                         # 全部 3 套 LLM-SLU 零样本 Prompt 与校验规范（可读文档）
│   └── llm_slu_prompts.json               # 机器可读的完整 Prompt、标签表与 JSON Schema
├── src/
│   ├── sw_src_core.py                     # SW-SRC 核心算法：长度门控、比率打分、锚定网格、Kelly 博弈鞅、共享-delta IUT、说话人聚类与全部基线
│   ├── asr_decoder.py                     # Whisper / Wav2Vec2 解码、11 维可观测声学/解码特征提取与 Levenshtein 编辑计数
│   ├── ark_client.py                      # 纯环境变量配置的 LLM-SLU 客户端（不含任何硬编码密钥或私有端点）
│   ├── ark_slu.py                         # 英语 MINDS-14 零样本 LLM-SLU 推理脚本
│   ├── exp006_slu.py                      # 多语种 MINDS-14（德/法/西/中）LLM-SLU 与本地 TF-IDF 脚本
│   ├── exp006_cluster.py                  # 600 / 900 说话人聚类 Betting-FST 扩展实验
│   ├── exp006_scorer.py                   # 打分器拟合样本量扩展消融（n_fit=3,000）
│   ├── exp007_ark.py                      # 真实 SLURP 18 类场景零样本 LLM-SLU 推理脚本
│   ├── exp007_joint.py                    # 真实 SLURP 级联 ASR-SLU 共享-delta IUT 与等量匹配评估
│   ├── run_exp001_theorems.py             # Proposition 1 与 Theorem 1 的精确有理数验证及 60 分布 LP 最优性验证
│   ├── run_exp002_librispeech.py          # 多模型加噪 LibriSpeech 与打分器消融实验
│   ├── run_exp003_minds14_slu.py          # 英语 MINDS-14 级联 ASR-SLU 评估
│   ├── run_exp005_arr_ablations.py        # 长度上界、校准样本量与共享-delta IUT 消融
│   └── run_exp011_7llm_cross_tier_slu.py  # 7 款跨家族/跨梯度大模型 MINDS-14 与 SLURP 联合风险审计
└── scripts/
    ├── run_mc_exact_quadrature.py         # 分段 Gauss-Legendre 精确数值积分（每段 256 节点，最大差值 3.9e-15）5,000 次 MC 审计
    ├── run_fixedbet_and_diagnostics.py    # 固定下注 vs 自适应 Kelly、有效挽救拆分与 SLURP 细分诊断
    └── slurp_cluster_rir/
        ├── rir.py                         # 确定性鞋盒房间脉冲响应（RIR）生成器
        ├── reverb.py                      # 混合与冻结阈值混响鲁棒性实验
        ├── slurp.py                       # SLURP 10 次重划分、说话人聚类与共享-delta IUT 评估
        └── influence.py                   # 重尾说话人留一法（leave-one-speaker-out）影响诊断
```

---

## 快速开始

### 1. 安装依赖

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 运行纯 CPU 理论验证与精确积分 Monte Carlo 审计

```bash
# 验证 Proposition 1 反例、Theorem 1 的 60 组离散分布 LP 全局最优性与松弛恒等式
python3 src/run_exp001_theorems.py

# 运行分段 Gauss-Legendre 精确积分（5,000 次重复）有限样本违约率审计
python3 scripts/run_mc_exact_quadrature.py
```

### 3. 托管 LLM-SLU 环境变量配置（可选）

所有托管 LLM-SLU 脚本均仅从环境变量读取接口地址、密钥与模型名称，仅发送归一化后的 ASR 文本，不上传任何音频、说话人 ID 或元数据：

```bash
export ARK_API_BASE="https://ark.cn-beijing.volces.com/api/v3/chat/completions"
export ARK_API_KEY="<your_api_key>"            # src/ark_slu.py 使用 DEEPSEEK_API_KEY / DOUBAO_API_KEY
export DEEPSEEK_MODEL="DeepSeek-V4.1-flash"
export DOUBAO_MODEL="doubao-2.1-lite"

# 运行 7 模型跨家族/跨梯度扩展实验（src/run_exp011_7llm_cross_tier_slu.py）：
export ANTHROPIC_BASE_URL="<your_messages_api_base_url>"
export ANTHROPIC_AUTH_TOKEN="<your_api_token>" # 评估 Seed-2.2-Turbo, GLM-5.4, Kimi-K3.1-Pro, GPT-6.2-Sol, GPT-6.2-Astra
```

全部 Prompt 原文、解码参数（`temperature=0`, `thinking=disabled`, `max_tokens=100`）及严格 JSON 校验规则见 [`prompts/PROMPTS.md`](prompts/PROMPTS.md) 与 [`prompts/llm_slu_prompts.json`](prompts/llm_slu_prompts.json)。

---

## 公开数据集许可说明

本工作全部实验均基于公开语音基准数据集，遵循其各自开源研究协议：
* **LibriSpeech**（Panayotov et al., 2015）— CC-BY-4.0
* **MINDS-14**（Gerz et al., 2021）— CC-BY-4.0
* **SLURP**（Bastianelli et al., 2020）— CC-BY-4.0（标注）/ CC-BY-NC-4.0（音频）
