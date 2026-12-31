# SW-SRC: Certifying Corpus-Level Error Rates for Selective Speech Recognition and Understanding

<p align="center"><b>English</b> | <a href="README_CN.md">中文</a></p>

Official core implementation and LLM-SLU prompt suite for **SW-SRC** (*Size-Weighted Fractional Selective Risk Control*), a finite-sample risk controller that directly certifies **corpus-level Word Error Rate ($\mathrm{cWER}$)** and **joint ASR–SLU error** in selective speech recognition and cascaded spoken language understanding pipelines.

---

## Motivation & Overview

<p align="center">
  <img src="assets/fig1_motivation.png" alt="Figure 1: ASR Hallucination and Risk Mismatch" width="460"/>
</p>

> **Figure 1 (Motivation: ASR Hallucination & Risk Mismatch).** On an 8-word LibriSpeech clip (15 dB), Whisper-tiny.en makes two substitutions ($D=2$), whereas Whisper-base.en enters a repetition loop ($D=110$), making the true ratio $D/N$ **$13.8\times$** the $[0,1]$-clipped loss. Clipped CRC and $\mathrm{uWER}_{\mathrm{clip}}$ can mask the burst and ignore reference-length weighting, risking $\mathrm{cWER}>\alpha$. **SW-SRC** gates hypothesis length ($H \le H_{\max}$) without clipping and certifies conditional $\mathrm{cWER} \le \alpha$ at confidence $1-\delta$ via Betting-FST.

Automatic Speech Recognition (ASR) is evaluated by **corpus Word Error Rate**:

$$\mathrm{cWER}(A) = \frac{\mathbb{E}[D\,A(X)]}{\mathbb{E}[N\,A(X)]},$$

where $N \ge 1$ is the reference word count, $D \ge 0$ is the unit-cost Levenshtein edit distance, and $A(X) \in [0, 1]$ is a selective acceptance rule. Existing distribution-free selective risk controllers (CRC, LTT, SGR) instead calibrate utterance-averaged ($\mathrm{uWER}$), $[0,1]$-clipped, or unconditional proxies.

### Architecture

<p align="center">
  <img src="assets/fig2_architecture.png" alt="Figure 2: SW-SRC Architecture" width="96%"/>
</p>

> **Figure 2 (SW-SRC Calibration & Routing Pipeline).** Given frozen ASR outputs (Whisper / Wav2Vec2), SW-SRC first applies an observable hypothesis-length gate $H(X) \le H_{\max}$ (bounding $D \le D_{\mathrm{cap}}$ without $[0,1]$ clipping). On $\mathcal{D}_{\mathrm{fit}}$, it fits the ratio scorer $\hat{\rho}(v)=\hat{D}(v)/\hat{N}(v)$ and anchors the threshold grid $\Lambda_{\mathrm{FST}}=(\lambda_1 > \dots > \lambda_M)$. On held-out $\mathcal{D}_{\mathrm{cal}}$, it scans $\Lambda_{\mathrm{FST}}$ sequentially via predictable Kelly Betting-FST (for $\mathrm{cWER}\le \alpha$) and exact Clopper–Pearson testing (for $\mathrm{SLU}_{\mathrm{err}}\le \beta$) in a **shared-$\delta$ Intersection–Union Test (IUT)**, stopping at the first failure to return $\hat{\lambda}$. At test time, accepted utterances route to SLU while abstained audio routes to human review or clarification.

**SW-SRC** closes this gap with four core components:

1. **Exact Proxy-Mismatch Characterization (Proposition 1):** Derives the exact covariance identity $\mathrm{cWER}(A) - \mathrm{uWER}(A) = \mathrm{Cov}(N, D/N \mid A=1)/\mathbb{E}[N \mid A=1]$ and constructive counterexamples showing how utterance averaging, $[0,1]$ clipping of insertion loops ($D > N$), and unconditional control violate conditional $\mathrm{cWER}$ targets or waste accepted word volume.
2. **Population-Optimal Rule (Theorem 1):** Shows that maximizing accepted reference words subject to $\mathrm{cWER}(A) \le \alpha$ is solved by thresholding the conditional edit-to-word ratio $\rho(v) = \mathbb{E}[D \mid V=v] / \mathbb{E}[N \mid V=v]$ (while empirically finding that practical gains come from the betting test and shared-$\delta$ IUT rather than from $\hat\rho$ over $\hat u$).
3. **Observable Length Gate + Predictable Betting-FST (Theorem 2):** Gating hypothesis length by an observable threshold $H(X) \le H_{\max}$ bounds $D \le D_{\mathrm{cap}} = \max(N_{\max}, H_{\max})$ without $[0,1]$ clipping. Combined with Dinkelbach residuals $Z_i(\lambda; \alpha) = (D_i - \alpha N_i) A_\lambda(X_i)$, a $\mathcal{D}_{\mathrm{fit}}$-anchored threshold grid, and predictable Kelly betting martingales (Fixed-Sequence Testing), SW-SRC certifies $\mathrm{cWER} \le \alpha$ at finite sample sizes without monotonicity assumptions or $\log M$ Bonferroni penalties.
4. **Joint Cascaded ASR–SLU Certification via Shared-$\delta$ IUT:** Pairs Betting-FST (for $\mathrm{cWER} \le \alpha_{\mathrm{WER}}$) with exact Clopper–Pearson testing (for $\mathrm{SLU\text{-}err} \le \alpha_{\mathrm{SLU}}$) using a shared-$\delta$ Intersection–Union Test, eliminating the anchor-shift collapse of conservative $\delta/2$ splitting.

---

## Key Empirical Highlights

| Benchmark / Audit | Headline Result |
|---|---|
| **Synthetic MC (exact split Gauss–Legendre quadrature, 5,000 trials, $\alpha=0.10, \delta=0.05$)** | **SW-SRC** achieves **$75.9\%$ word coverage** with **$0.0030$ violations**, where Hoeffding and Maurer–Pontil range bounds collapse to **$0.0\%$** coverage, Clipped CRC violates at **$1.0000$**, Plug-In violates at **$0.5072$** (gated **$0.5060$**), and asymptotic Studentized+FST violates $\delta$ at **$0.0682$**. |
| **Noisy & Full LibriSpeech (Whisper + Wav2Vec2)** | Satisfies $\mathrm{cWER} \le \alpha$ on every active Whisper cell (e.g., **$91.1\%$ coverage at $8.37\%$ $\mathrm{cWER}$** on Whisper-small.en, $\alpha=0.10$; **$95.0\%$ coverage** on Whisper-medium at $\alpha=0.05$ with $n_{\mathrm{cal}}=4{,}257$, where Maurer–Pontil stays at $0\%$). |
| **600- & 900-Speaker LibriSpeech Cluster Scaling** | Speaker-cluster Betting-FST achieves **$70$ zero-violation binding rescues** at $\alpha \in \{0.08, 0.10\}$ and **$0$ violations across all $960$ cells**. |
| **MINDS-14 (English + `de/fr/es/zh-CN`) & 7-LLM Hosted SLU** | Shared-$\delta$ IUT eliminates the $\delta/2$ anchor-shift drop (recovering **$71.3\%$ coverage** on Whisper-large-v3 + Seed-2.1-Lite with **$0/13$ active violations**), cuts intent error by **$1.74$ pp** ($p=0.0018$) over coverage-matched ASR-only on Whisper-tiny.en, and holds **$0/41$ active violations** across all **7 hosted LLMs (`126` cells across 5 model families)** where frontier semantic recovery (`98.23%` on `42.9%`-cWER Wav2Vec2-large with GPT-6.2-Astra) multiplies SLU-only SGR joint violations **$4.5\times$** (`9/18` against `2/18`). |
| **Real SLURP (128 baseline & 7-LLM cross-tier audit)** | Yields **$28$ baseline rescues** (**$351$ over 10 resplits**, `$-6.97$` pp count-matched SLU $\Delta$, $p=0.0010$). Scaling across **7 zero-shot routers** (`DS-V4.1-Flash`, `Seed-2.1-Lite`, `Seed-2.2-Turbo`, `GLM-5.4`, `Kimi-K3.1-Pro`, `GPT-6.2-Sol`, `GPT-6.2-Astra`) lifts accuracy to **`83.60%`**, reaches **`51` primary (`602` resplit) rescues** (`$-5.57$` pp pooled $\Delta$), and cuts primary SLU misses monotonically from **`9/12` to `0/9`** (`0/80` WER misses), while `10`-resplit diagnostics (`85/316` with heavy-tail speaker `ME-144` in test against `27/448` without) show why speaker exchangeability remains decisive. |
| **Acoustic Reverberation ($T_{60} \in [0.0, 0.9]\,\mathrm{s}$)** | Mixed-$T_{60}$ Betting-FST passes **$9/9$ active targets** with $0$ violations; under frozen $\alpha=0.08$ thresholds, Whisper-large-v3 loses **$0.28$ pp** coverage at $T_{60}=0.9\,\mathrm{s}$ compared with **$53.75$ pp** for Wav2Vec2-large. |

---

## Repository Structure

```text
SW-SRC/
├── README.md                              # English documentation
├── README_CN.md                           # Chinese documentation (中文说明)
├── requirements.txt                       # Python dependencies
├── assets/
│   ├── fig1_motivation.png                # Figure 1: ASR hallucination & proxy mismatch
│   └── fig2_architecture.png              # Figure 2: SW-SRC calibration & shared-delta IUT pipeline
├── prompts/
│   ├── PROMPTS.md                         # Human-readable LLM-SLU prompts & validation rules
│   └── llm_slu_prompts.json               # Machine-readable exact prompts & JSON schemas
├── src/
│   ├── sw_src_core.py                     # Core SW-SRC algorithm, betting-FST, shared-delta IUT, cluster betting, baselines
│   ├── asr_decoder.py                     # Whisper / Wav2Vec2 decoding, 11 observable features, Levenshtein edits
│   ├── ark_client.py                      # Environment-configured LLM-SLU client (zero hardcoded credentials)
│   ├── ark_slu.py                         # English MINDS-14 zero-shot LLM-SLU runner
│   ├── exp006_slu.py                      # Multilingual MINDS-14 (de/fr/es/zh-CN) LLM-SLU & TF-IDF runner
│   ├── exp006_cluster.py                  # Speaker-cluster Betting-FST scaling (600/900 speakers)
│   ├── exp006_scorer.py                   # Scorer sample-size scaling ablation (n_fit=3,000)
│   ├── exp007_ark.py                      # Real SLURP zero-shot LLM-SLU scenario classification
│   ├── exp007_joint.py                    # Real SLURP joint ASR-SLU shared-delta IUT evaluation
│   ├── run_exp001_theorems.py             # Exact rational verification of Prop. 1 & Thm. 1 + LP optimality
│   ├── run_exp002_librispeech.py          # Multi-ASR noisy LibriSpeech & scorer ablation
│   ├── run_exp003_minds14_slu.py          # English MINDS-14 cascaded ASR-SLU evaluation
│   ├── run_exp005_arr_ablations.py        # Cap / sample-size / shared-delta IUT ablations
│   └── run_exp011_7llm_cross_tier_slu.py  # 7-LLM cross-family & cross-tier MINDS-14 + SLURP audit
└── scripts/
    ├── run_mc_exact_quadrature.py         # Exact split Gauss-Legendre quadrature (256 nodes/interval) 5,000-trial MC audit
    ├── run_fixedbet_and_diagnostics.py    # Matched fixed-bet vs Kelly, cluster rescue, and SLURP breakdown diagnostics
    └── slurp_cluster_rir/
        ├── rir.py                         # Deterministic shoebox Room Impulse Response (RIR) generator
        ├── reverb.py                      # Mixed & frozen-threshold reverberation audit
        ├── slurp.py                       # 10-resplit SLURP speaker-cluster & shared-delta IUT audit
        └── influence.py                   # Heavy-tail leave-one-speaker-out influence diagnostic
```

---

## Quick Start

### 1. Install Dependencies

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Self-Contained Theoretical & Exact Quadrature Verification (CPU only)

```bash
# Exact rational counterexamples, 60-law LP optimality verification, and synthetic tests
python3 src/run_exp001_theorems.py

# High-precision split Gauss-Legendre quadrature (max diff 3.9e-15) 5,000-trial MC audit
python3 scripts/run_mc_exact_quadrature.py
```

### 3. Hosted LLM-SLU Configuration (Optional)

All hosted LLM-SLU scripts read credentials and model names exclusively from environment variables (no keys or personal endpoints are stored in the repository):

```bash
export ARK_API_BASE="https://ark.cn-beijing.volces.com/api/v3/chat/completions"
export ARK_API_KEY="<your_api_key>"            # or DEEPSEEK_API_KEY / DOUBAO_API_KEY for src/ark_slu.py
export DEEPSEEK_MODEL="DeepSeek-V4.1-flash"
export DOUBAO_MODEL="doubao-2.1-lite"

# For the 7-LLM cross-family & cross-tier runner (src/run_exp011_7llm_cross_tier_slu.py):
export ANTHROPIC_BASE_URL="<your_messages_api_base_url>"
export ANTHROPIC_AUTH_TOKEN="<your_api_token>" # evaluates Seed-2.2-Turbo, GLM-5.4, Kimi-K3.1-Pro, GPT-6.2-Sol, GPT-6.2-Astra
```

See [`prompts/PROMPTS.md`](prompts/PROMPTS.md) and [`prompts/llm_slu_prompts.json`](prompts/llm_slu_prompts.json) for all exact prompts, label sets, and strict JSON validation rules.

---

## Datasets

All experiments use publicly available speech benchmarks under their respective open research licenses:
* **LibriSpeech** (Panayotov et al., 2015) — CC-BY-4.0
* **MINDS-14** (Gerz et al., 2021) — CC-BY-4.0
* **SLURP** (Bastianelli et al., 2020) — CC-BY-4.0 (annotations) / CC-BY-NC-4.0 (audio)
