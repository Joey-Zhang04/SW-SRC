"""Core algorithms for SW-SRC: Length-Weighted Fractional Selective Risk Control
for Corpus Word Error Rate (cWER) and Cascaded Spoken Language Understanding (SLU).

Implements:
- Exact text normalization and unit-cost word Levenshtein distance (D, N, H)
- Observable acoustic & decoding feature extraction phi(x)
- Sample-split matched-feature predictors: rho_hat(phi(x)), u_hat(phi(x)), avg_logprob
- D_fit-anchored ordered FST grid construction (strictly independent of D_cal, D_test)
- SW-SRC: mu_0-centered predictable betting martingale (Waudby-Smith & Ramdas, 2024) + LTT FST
- Speaker-cluster-aggregated Betting-FST sensitivity audit
- Joint 2D ASR+SLU Betting-FST + Exact Clopper-Pearson SLU control (Theorem 3 Part 2)
- Baselines: Uncalibrated, Plug-In cWER, Clipped [0,1] CRC, Utterance SCRC,
  Non-Monotone CRC, Maurer-Pontil + Bonferroni, Maurer-Pontil + FST,
  Hoeffding + FST, Studentized Asymptotic Dinkelbach + FST, SGR Clopper-Pearson SLU
- Speaker-clustered block bootstrap (1,000 resamples) on fixed held-out test folds
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# 1. Text Normalization & Exact Unit-Cost Word Levenshtein Distance
# ---------------------------------------------------------------------------

_PUNCT_RE = re.compile(r"[^a-z0-9'\s]+")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> List[str]:
    """Standard English ASR text normalization returning a list of words."""
    if not text:
        return []
    s = text.lower().replace("-", " ")
    s = _PUNCT_RE.sub(" ", s)
    s = s.replace(" '", " ").replace("' ", " ").strip("'")
    s = _SPACE_RE.sub(" ", s).strip()
    if not s:
        return []
    return s.split(" ")


def word_levenshtein(ref_words: Sequence[str], hyp_words: Sequence[str]) -> Tuple[int, int, int]:
    """Exact unit-cost word Levenshtein distance returning (D, N, H).

    Guarantees D <= max(N, H) deterministically (Lemma 1 of Theorem 3).
    """
    n = len(ref_words)
    h = len(hyp_words)
    if n == 0:
        return h, 0, h
    if h == 0:
        return n, n, 0

    prev = list(range(h + 1))
    curr = [0] * (h + 1)
    for i in range(1, n + 1):
        curr[0] = i
        rw = ref_words[i - 1]
        for j in range(1, h + 1):
            cost = 0 if rw == hyp_words[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + cost  # substitution / match
            )
        prev, curr = curr, prev
    d = prev[h]
    assert d <= max(n, h), f"Levenshtein invariant violated: D={d} > max(N={n}, H={h})"
    return d, n, h


def compute_corpus_metrics(
    D: np.ndarray,
    N: np.ndarray,
    A: np.ndarray,
    Y_slu: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute conditional corpus WER, utterance WER, word/utterance coverage, and SLU error."""
    A_bin = (A > 0.5).astype(np.float64)
    total_words = float(np.sum(N))
    acc_words = float(np.sum(N * A_bin))
    acc_edits = float(np.sum(D * A_bin))
    acc_utts = float(np.sum(A_bin))
    n_tot = float(len(N))

    if acc_words > 0.0:
        cwer = acc_edits / acc_words
    else:
        cwer = 0.0  # ASM-001 empty-set convention

    if acc_utts > 0.0:
        mask = A_bin > 0.5
        w = D[mask] / np.maximum(N[mask], 1.0)
        uwer = float(np.mean(w))
        uwer_clip = float(np.mean(np.minimum(w, 1.0)))
    else:
        uwer = 0.0
        uwer_clip = 0.0

    out = {
        "cwer": float(cwer),
        "uwer": float(uwer),
        "uwer_clip": float(uwer_clip),
        "word_coverage": float(acc_words / total_words) if total_words > 0 else 0.0,
        "utt_coverage": float(acc_utts / n_tot) if n_tot > 0 else 0.0,
        "accepted_words": float(acc_words),
        "accepted_utts": float(acc_utts),
        "total_words": float(total_words),
        "total_utts": float(n_tot),
    }
    if Y_slu is not None:
        if acc_utts > 0.0:
            out["slu_err"] = float(np.sum(Y_slu * A_bin) / acc_utts)
        else:
            out["slu_err"] = 0.0
    return out


# ---------------------------------------------------------------------------
# 2. Observable Acoustic + Decoding Feature Vector phi(x)
# ---------------------------------------------------------------------------

FEATURE_NAMES: List[str] = [
    "avg_logprob",
    "min_tok_logprob",
    "std_tok_logprob",
    "decoder_entropy",
    "audio_duration",
    "rms_energy_db",
    "snr_proxy_db",
    "hyp_word_count",
    "speaking_rate",
    "repetition_ratio",
    "char_per_word",
]


def extract_waveform_features(wav: np.ndarray, sr: int = 16000) -> Tuple[float, float, float]:
    """Purely observable waveform features: (duration_s, rms_energy_db, snr_proxy_db)."""
    wav = np.asarray(wav, dtype=np.float64)
    dur = float(len(wav)) / float(sr)
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    rms_db = float(20.0 * np.log10(rms + 1e-12))

    # 25ms frames with 10ms hop for observable frame-energy SNR proxy
    frame_len = max(1, int(0.025 * sr))
    hop = max(1, int(0.010 * sr))
    if len(wav) >= frame_len:
        n_frames = 1 + (len(wav) - frame_len) // hop
        idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop)[:, None]
        frames = wav[idx]
        frame_energy = np.mean(frames * frames, axis=1) + 1e-12
        frame_db = 10.0 * np.log10(frame_energy)
        snr_proxy = float(np.percentile(frame_db, 90) - np.percentile(frame_db, 10))
    else:
        snr_proxy = 0.0
    return dur, rms_db, snr_proxy


def build_feature_row(
    avg_logprob: float,
    min_tok_logprob: float,
    std_tok_logprob: float,
    decoder_entropy: float,
    audio_duration: float,
    rms_energy_db: float,
    snr_proxy_db: float,
    hyp_words: Sequence[str],
) -> List[float]:
    """Assemble the 11-dimensional observable summary feature vector phi(x)."""
    h = len(hyp_words)
    speaking_rate = float(h) / max(audio_duration, 0.1)
    if h > 0:
        unique_ratio = float(len(set(hyp_words))) / float(h)
        repetition_ratio = 1.0 - unique_ratio
        char_per_word = float(sum(len(w) for w in hyp_words)) / float(h)
    else:
        repetition_ratio = 1.0
        char_per_word = 0.0
    return [
        float(avg_logprob),
        float(min_tok_logprob),
        float(std_tok_logprob),
        float(decoder_entropy),
        float(audio_duration),
        float(rms_energy_db),
        float(snr_proxy_db),
        float(h),
        float(speaking_rate),
        float(repetition_ratio),
        float(char_per_word),
    ]


# ---------------------------------------------------------------------------
# 3. Matched-Feature Sample-Split Predictors (Strictly Trained on D_fit)
# ---------------------------------------------------------------------------

class MatchedFeatureScorers:
    """Fits matched-feature rho_hat(phi(x)) = D_hat/N_hat and u_hat(phi(x))
    using identical model architecture and identical features strictly on D_fit.
    """

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.model_D_gb = GradientBoostingRegressor(
            n_estimators=80, max_depth=3, learning_rate=0.06,
            subsample=0.8, min_samples_leaf=10, random_state=seed,
        )
        self.model_D_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])

        self.model_N_gb = GradientBoostingRegressor(
            n_estimators=80, max_depth=3, learning_rate=0.06,
            subsample=0.8, min_samples_leaf=10, random_state=seed + 1,
        )
        self.model_N_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])

        self.model_u_gb = GradientBoostingRegressor(
            n_estimators=80, max_depth=3, learning_rate=0.06,
            subsample=0.8, min_samples_leaf=10, random_state=seed + 2,
        )
        self.model_u_ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])
        self._fitted = False

    def fit(self, X_fit: np.ndarray, D_fit: np.ndarray, N_fit: np.ndarray) -> "MatchedFeatureScorers":
        X_fit = np.asarray(X_fit, dtype=np.float64)
        D_fit = np.asarray(D_fit, dtype=np.float64)
        N_fit = np.asarray(N_fit, dtype=np.float64)
        W_fit = D_fit / np.maximum(N_fit, 1.0)

        # Predict D on log1p scale? Direct MSE is unbiased for conditional expectation E[D|Z]!
        # Using 0.5*GBR + 0.5*Ridge stabilizes variance on moderate D_fit sizes (n=500-800).
        self.model_D_gb.fit(X_fit, D_fit)
        self.model_D_ridge.fit(X_fit, D_fit)

        self.model_N_gb.fit(X_fit, N_fit)
        self.model_N_ridge.fit(X_fit, N_fit)

        self.model_u_gb.fit(X_fit, W_fit)
        self.model_u_ridge.fit(X_fit, W_fit)
        self._fitted = True
        return self

    def predict_rho_hat(self, X: np.ndarray) -> np.ndarray:
        """Predict estimated length-ratio rho_hat(phi(x)) = D_hat(phi(x)) / N_hat(phi(x))."""
        assert self._fitted
        X = np.asarray(X, dtype=np.float64)
        d_hat = np.maximum(0.0, 0.65 * self.model_D_gb.predict(X) + 0.35 * self.model_D_ridge.predict(X))
        n_hat = np.maximum(1.0, 0.65 * self.model_N_gb.predict(X) + 0.35 * self.model_N_ridge.predict(X))
        return d_hat / n_hat

    def predict_u_hat(self, X: np.ndarray) -> np.ndarray:
        """Predict estimated utterance WER u_hat(phi(x)) = E_hat[D/N | phi(x)]."""
        assert self._fitted
        X = np.asarray(X, dtype=np.float64)
        u_hat = np.maximum(0.0, 0.65 * self.model_u_gb.predict(X) + 0.35 * self.model_u_ridge.predict(X))
        return u_hat

    def score_rho(self, X: np.ndarray) -> np.ndarray:
        """Higher-is-better confidence score s_rho(x) = -rho_hat(phi(x))."""
        return -self.predict_rho_hat(X)

    def score_u(self, X: np.ndarray) -> np.ndarray:
        """Higher-is-better confidence score s_u(x) = -u_hat(phi(x))."""
        return -self.predict_u_hat(X)


# ---------------------------------------------------------------------------
# 4. Predictable Betting Martingale E-Value (Waudby-Smith & Ramdas, 2024)
# ---------------------------------------------------------------------------

def betting_evalue_single_perm(
    U: np.ndarray,
    mu0: float,
    bet_cap_frac: float = 0.90,
    method: str = "kelly",
) -> float:
    """Compute exact mu_0-centered predictable betting e-value K_n on an ordered array U in [0,1].

    Tests H0: E[U] <= mu0 vs H1: E[U] > mu0.
    Every bet gamma_i is strictly F_{i-1}-measurable and bounded in [0, bet_cap_frac / mu0),
    guaranteeing 1 + gamma_i (U_i - mu0) >= 1 - bet_cap_frac > 0 and E[K_n] <= 1 under H0.

    method='kelly' computes the vectorized exact Predictable Plug-In Empirical Kelly
    wealth process (Waudby-Smith & Ramdas, 2024):
      gamma_i = clip( (sum_{j<i} x_j) / (v_prior + sum_{j<i} x_j^2), 0, bet_cap_frac/mu0 )
    with gamma_i = 0 for i < 3, where x_j = U_j - mu0.
    """
    n = len(U)
    if n == 0:
        return 1.0
    cap = (bet_cap_frac / mu0) - 1e-12
    x = np.asarray(U, dtype=np.float64) - mu0  # in [-mu0, 1 - mu0]

    # Vectorized exact F_{i-1}-predictable cumulative sums (strictly j < i)
    v_prior = max((1.0 - mu0) ** 2, 1e-6)
    cs_x = np.empty(n, dtype=np.float64)
    cs_x[0] = 0.0
    if n > 1:
        cs_x[1:] = np.cumsum(x[:-1])

    cs_x2 = np.empty(n, dtype=np.float64)
    cs_x2[0] = v_prior
    if n > 1:
        cs_x2[1:] = v_prior + np.cumsum(x[:-1] * x[:-1])

    g = np.clip(cs_x / cs_x2, 0.0, cap)
    g[: min(3, n)] = 0.0
    logK_kelly = float(np.sum(np.log(1.0 + g * x)))

    if method == "kelly":
        return math.exp(min(logK_kelly, 700.0))

    # Optional Strategy B: Online Newton Step (ONS, Cutkosky & Orabona 2018 / Waudby-Smith & Ramdas 2024)
    g_ons = 0.0
    A_ons = 1.0
    step_const = 2.0 / (2.0 - math.log(3.0))
    logK_ons = 0.0
    for i in range(n):
        xi = float(x[i])
        val = 1.0 + g_ons * xi
        logK_ons += math.log(val)
        grad = -xi / val
        A_ons += grad * grad
        g_ons = g_ons - step_const * grad / A_ons
        if g_ons < 0.0:
            g_ons = 0.0
        elif g_ons > cap:
            g_ons = cap

    if method == "ons":
        return math.exp(min(logK_ons, 700.0))

    m = max(logK_kelly, logK_ons)
    if m > 700.0:
        return math.exp(700.0)
    return 0.5 * math.exp(logK_kelly) + 0.5 * math.exp(logK_ons)


def betting_pvalue(
    Z: np.ndarray,
    a_max: float,
    b_max: float,
    n_perms: int = 5,
    seed: int = 42,
    bet_cap_frac: float = 0.90,
) -> Tuple[float, float]:
    """Compute exact finite-sample betting p-value and averaged e-value for H0: E[Z] > 0.

    Maps Z_i in [-a_max, b_max] -> U_i = (b_max - Z_i) / (b_max + a_max) in [0, 1],
    null mean mu0 = b_max / (b_max + a_max).
    Averages K_n over n_perms independent seeded permutations of D_cal (preserving E[K_bar] <= 1).
    Returns (p_value, e_value).
    """
    S = a_max + b_max
    assert S > 0.0
    # Verify boundedness invariant strictly (allow 1e-9 float tolerance only)
    if len(Z) == 0:
        return 1.0, 1.0
    if np.any(Z < -a_max - 1e-9) or np.any(Z > b_max + 1e-9):
        raise ValueError(
            f"ASM-002 bound violated! Z range [{np.min(Z):.4f}, {np.max(Z):.4f}] "
            f"outside [-{a_max:.4f}, {b_max:.4f}]."
        )
    U = np.clip((b_max - Z) / S, 0.0, 1.0)
    mu0 = b_max / S

    rng = np.random.default_rng(seed)
    e_vals = []
    for _ in range(n_perms):
        perm = rng.permutation(len(U))
        e_vals.append(betting_evalue_single_perm(U[perm], mu0, bet_cap_frac=bet_cap_frac))
    e_bar = float(np.mean(e_vals))
    p_val = min(1.0, 1.0 / max(e_bar, 1e-300))
    return p_val, e_bar


# ---------------------------------------------------------------------------
# 5. D_fit-Anchored FST Grid Builder (Zero Peek at D_cal or D_test!)
# ---------------------------------------------------------------------------

def build_dfit_fst_grid(
    s_fit: np.ndarray,
    D_fit: np.ndarray,
    N_fit: np.ndarray,
    H_fit: np.ndarray,
    H_max: int,
    alpha: float,
    N_max: int,
    grid_size: int = 40,
    Y_slu_fit: Optional[np.ndarray] = None,
    alpha_slu: Optional[float] = None,
) -> np.ndarray:
    """Build ordered FST threshold sequence Lambda_FST = (lambda_1, ..., lambda_M) strictly on D_fit.

    lambda_1 is chosen on D_fit to maximize estimated betting drift while staying safely
    below alpha (and alpha_slu if joint), avoiding cold-start collapse at tiny coverage.
    Subsequent thresholds step downward toward more permissive acceptance (increasing coverage).
    """
    s_fit = np.asarray(s_fit, dtype=np.float64)
    gated = H_fit <= H_max
    if np.sum(gated) < 5:
        return np.array([float(np.min(s_fit)) - 1e-6], dtype=np.float64)

    s_gated = s_fit[gated]
    # Dense candidate quantiles from 5% to 100% acceptance of gated utterances
    quantiles = np.linspace(0.95, 0.0, 80)
    cands = np.unique(np.quantile(s_gated, quantiles))[::-1]  # descending (strict -> permissive)
    # Include an explicit accept-all-gated endpoint
    min_cand = float(np.min(s_gated)) - 1e-6
    if len(cands) == 0 or cands[-1] > min_cand:
        cands = np.append(cands, min_cand)

    # Estimate betting power proxy on D_fit for each candidate to select anchor lambda_1:
    # Log-wealth growth rate is proportional to (-mean(Z)) / sqrt(var(Z) + eps)
    # when mean(Z) < 0, and we want comfortable margin so P_cal(reject at k=1) is near 1.
    best_idx = 0
    best_power = -1e18
    a_max = alpha * float(N_max)
    b_max = float(max(N_max, H_max))
    S = a_max + b_max
    mu0 = b_max / S
    cap = 0.90 / mu0

    for idx, lam in enumerate(cands):
        A = (s_fit >= lam) & gated
        acc_cnt = int(np.sum(A))
        if acc_cnt < max(10, int(0.05 * len(s_fit))):
            continue
        Z = (D_fit - alpha * N_fit) * A.astype(np.float64)
        x = (b_max - Z) / S - mu0
        mean_x = float(np.mean(x))
        var_x = float(np.mean(x * x)) + 1e-9
        if mean_x <= 0.0:
            power = mean_x * 1e3
        else:
            g_star = min(mean_x / var_x, cap)
            # Expected single-sample log-wealth growth
            power = float(np.mean(np.log(np.maximum(1.0 + g_star * x, 1e-12))))

        # If joint ASR+SLU, also penalize thresholds whose SLU risk is close to alpha_slu
        if Y_slu_fit is not None and alpha_slu is not None:
            slu_r = float(np.mean(Y_slu_fit[A]))
            if slu_r >= 0.85 * alpha_slu:
                power -= 10.0 * (slu_r - 0.85 * alpha_slu + 0.01)
            else:
                # KL divergence power of binomial test: acc_frac * KL(slu_r || alpha_slu)
                kl = 0.0
                if slu_r > 0:
                    kl += slu_r * math.log(slu_r / alpha_slu)
                if slu_r < 1:
                    kl += (1.0 - slu_r) * math.log((1.0 - slu_r) / (1.0 - alpha_slu))
                slu_power = (acc_cnt / float(len(s_fit))) * kl
                power = min(power, slu_power)

        if power > best_power:
            best_power = power
            best_idx = idx

    # Build ordered sequence starting at anchor cands[best_idx] and stepping toward permissive
    tail = cands[best_idx:]
    if len(tail) > grid_size:
        sel_idx = np.unique(np.round(np.linspace(0, len(tail) - 1, grid_size)).astype(int))
        seq = tail[sel_idx]
    else:
        seq = tail
    return np.asarray(seq, dtype=np.float64)


# ---------------------------------------------------------------------------
# 6. All Calibration Methods (Theorem 3 + Baselines)
# ---------------------------------------------------------------------------

def exact_clopper_pearson_pvalue(k_err: int, m_acc: int, alpha_slu: float) -> float:
    """Exact one-sided Clopper-Pearson p-value for H0: r_slu > alpha_slu (p=1 if m_acc=0)."""
    if m_acc <= 0:
        return 1.0
    return float(stats.binom.cdf(int(k_err), int(m_acc), float(alpha_slu)))


def calibrate_sw_src_betting_fst(
    s_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    H_cal: np.ndarray,
    lambda_seq: np.ndarray,
    H_max: int,
    N_max: int,
    alpha: float,
    delta: float = 0.05,
    n_perms: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Theorem 3 Part 1: D_fit-anchored Betting-FST (SW-SRC) for corpus WER."""
    a_max = alpha * float(N_max)
    b_max = float(max(N_max, H_max))
    gated = H_cal <= H_max
    selected = math.inf
    steps_passed = 0
    p_trace = []

    for k, lam in enumerate(lambda_seq):
        A = ((s_cal >= lam) & gated).astype(np.float64)
        Z = (D_cal - alpha * N_cal) * A
        pval, eval_k = betting_pvalue(Z, a_max, b_max, n_perms=n_perms, seed=seed + k)
        p_trace.append(pval)
        if pval <= delta:
            selected = float(lam)
            steps_passed = k + 1
        else:
            break

    return {
        "method": "SW-SRC (Betting-FST)",
        "lambda_hat": selected,
        "H_max": int(H_max),
        "steps_passed": steps_passed,
        "grid_len": len(lambda_seq),
        "first_pvalue": p_trace[0] if p_trace else 1.0,
    }


def calibrate_cluster_betting_fst(
    s_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    H_cal: np.ndarray,
    speaker_cal: Sequence[Any],
    lambda_seq: np.ndarray,
    H_max: int,
    N_max_per_utt: int,
    max_utts_per_spk_fit: int,
    alpha: float,
    delta: float = 0.05,
    n_perms: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Speaker-cluster-aggregated Betting-FST sensitivity audit.

    Aggregates (D_i, N_i) within each speaker cluster g (capping each speaker to at most
    K_spk = max_utts_per_spk_fit utterances via an observable deterministic truncation
    inside the rule so cluster-level ASM-002 holds strictly without peeking at D_cal).
    """
    gated = H_cal <= H_max
    spk_to_idx: Dict[Any, List[int]] = {}
    for idx, spk in enumerate(speaker_cal):
        spk_to_idx.setdefault(spk, []).append(idx)

    # Observable per-speaker truncation to K_spk ensures exact cluster-level upper bound
    K_spk = max(1, int(max_utts_per_spk_fit))
    a_max_g = alpha * float(N_max_per_utt * K_spk)
    b_max_g = float(max(N_max_per_utt, H_max) * K_spk)

    spk_lists = [idxs[:K_spk] for idxs in spk_to_idx.values()]
    selected = math.inf
    steps_passed = 0
    for k, lam in enumerate(lambda_seq):
        Z_g = np.zeros(len(spk_lists), dtype=np.float64)
        for g_idx, idxs in enumerate(spk_lists):
            idx_arr = np.array(idxs, dtype=int)
            A_g = ((s_cal[idx_arr] >= lam) & gated[idx_arr]).astype(np.float64)
            Z_g[g_idx] = float(np.sum((D_cal[idx_arr] - alpha * N_cal[idx_arr]) * A_g))
        pval, _ = betting_pvalue(Z_g, a_max_g, b_max_g, n_perms=n_perms, seed=seed + 1000 + k)
        if pval <= delta:
            selected = float(lam)
            steps_passed = k + 1
        else:
            break

    return {
        "method": "Speaker-Cluster Betting-FST",
        "lambda_hat": selected,
        "H_max": int(H_max),
        "n_speakers": len(spk_lists),
        "K_spk_cap": K_spk,
        "steps_passed": steps_passed,
    }


def calibrate_maurer_pontil(
    s_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    H_cal: np.ndarray,
    lambda_seq: np.ndarray,
    H_max: int,
    N_max: int,
    alpha: float,
    delta: float = 0.05,
    mode: str = "bonferroni",
) -> Dict[str, Any]:
    """Maurer-Pontil (2009) empirical Bernstein bound with either Bonferroni or FST."""
    n = len(s_cal)
    S = alpha * float(N_max) + float(max(N_max, H_max))
    gated = H_cal <= H_max
    M = max(1, len(lambda_seq))
    d_eff = (delta / float(M)) if mode == "bonferroni" else delta
    selected = math.inf
    steps_passed = 0

    for k, lam in enumerate(lambda_seq):
        A = ((s_cal >= lam) & gated).astype(np.float64)
        Z = (D_cal - alpha * N_cal) * A
        z_bar = float(np.mean(Z))
        s2 = float(np.var(Z, ddof=1)) if n > 1 else 0.0
        log_term = math.log(2.0 / d_eff)
        rad = math.sqrt(2.0 * s2 * log_term / float(n)) + (7.0 * S * log_term) / (3.0 * float(max(n - 1, 1)))
        passed = (z_bar + rad <= 0.0)
        if mode == "fst":
            if passed:
                selected = float(lam)
                steps_passed = k + 1
            else:
                break
        else:
            # Bonferroni allows taking the most permissive passing threshold across the grid
            if passed:
                selected = float(lam)
                steps_passed += 1

    return {
        "method": f"Maurer-Pontil + {'Bonferroni' if mode == 'bonferroni' else 'FST'}",
        "lambda_hat": selected,
        "H_max": int(H_max),
        "steps_passed": steps_passed,
    }


def calibrate_hoeffding_fst(
    s_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    H_cal: np.ndarray,
    lambda_seq: np.ndarray,
    H_max: int,
    N_max: int,
    alpha: float,
    delta: float = 0.05,
) -> Dict[str, Any]:
    """Hoeffding bound on bounded Z_i(lambda; alpha) + FST."""
    n = len(s_cal)
    S = alpha * float(N_max) + float(max(N_max, H_max))
    gated = H_cal <= H_max
    rad = S * math.sqrt(math.log(1.0 / delta) / (2.0 * float(n)))
    selected = math.inf
    steps_passed = 0
    for k, lam in enumerate(lambda_seq):
        A = ((s_cal >= lam) & gated).astype(np.float64)
        Z = (D_cal - alpha * N_cal) * A
        if float(np.mean(Z)) + rad <= 0.0:
            selected = float(lam)
            steps_passed = k + 1
        else:
            break
    return {
        "method": "Hoeffding + FST",
        "lambda_hat": selected,
        "H_max": int(H_max),
        "steps_passed": steps_passed,
    }


def calibrate_studentized_fst(
    s_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    H_cal: np.ndarray,
    lambda_seq: np.ndarray,
    H_max: int,
    alpha: float,
    delta: float = 0.05,
) -> Dict[str, Any]:
    """Asymptotic Studentized Dinkelbach t-test + FST (NOT finite-sample PAC valid)."""
    n = len(s_cal)
    gated = H_cal <= H_max
    t_crit = float(stats.t.ppf(1.0 - delta, df=max(n - 1, 1)))
    selected = math.inf
    steps_passed = 0
    for k, lam in enumerate(lambda_seq):
        A = ((s_cal >= lam) & gated).astype(np.float64)
        Z = (D_cal - alpha * N_cal) * A
        se = float(np.std(Z, ddof=1)) / math.sqrt(float(n)) if n > 1 else 0.0
        if se == 0.0:
            passed = float(np.mean(Z)) < 0.0
        else:
            passed = (float(np.mean(Z)) + t_crit * se <= 0.0)
        if passed:
            selected = float(lam)
            steps_passed = k + 1
        else:
            break
    return {
        "method": "Studentized Dinkelbach + FST (Asymp.)",
        "lambda_hat": selected,
        "H_max": int(H_max),
        "steps_passed": steps_passed,
    }


def calibrate_plugin_cwer(
    s_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    H_cal: np.ndarray,
    lambda_seq: np.ndarray,
    H_max: int,
    alpha: float,
    use_gate: bool = False,
) -> Dict[str, Any]:
    """Plug-in empirical cWER thresholding (most permissive threshold with empirical cWER <= alpha)."""
    gated = (H_cal <= H_max) if use_gate else np.ones_like(H_cal, dtype=bool)
    selected = math.inf
    for lam in lambda_seq:
        A = (s_cal >= lam) & gated
        acc_n = float(np.sum(N_cal[A]))
        if acc_n > 0.0 and (float(np.sum(D_cal[A])) / acc_n) <= alpha:
            selected = float(lam)
    return {
        "method": "Plug-In Empirical cWER",
        "lambda_hat": selected,
        "H_max": int(H_max) if use_gate else 10**9,
    }


def calibrate_clipped_crc(
    s_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    lambda_seq: np.ndarray,
    alpha: float,
) -> Dict[str, Any]:
    """Angelopoulos et al. (2024) standard [0,1]-clipped unconditional CRC:
    selects most permissive lambda with (n/(n+1)) * mean(min(D/N, 1) * A_lambda) + 1/(n+1) <= alpha.
    """
    n = float(len(s_cal))
    w_clip = np.minimum(D_cal / np.maximum(N_cal, 1.0), 1.0)
    # Build full descending grid including permissive tail
    cands = np.sort(np.unique(np.concatenate([lambda_seq, [float(np.min(s_cal)) - 1e-6]])))[::-1]
    selected = math.inf
    for lam in cands:
        A = (s_cal >= lam).astype(np.float64)
        r_hat = float(np.mean(w_clip * A))
        if ((n / (n + 1.0)) * r_hat + (1.0 / (n + 1.0))) <= alpha:
            selected = float(lam)
    return {
        "method": "Clipped [0,1] CRC (Angelopoulos '24)",
        "lambda_hat": selected,
        "H_max": 10**9,
    }


def calibrate_utterance_scrc(
    s_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    lambda_seq: np.ndarray,
    alpha: float,
    delta: float = 0.05,
    n_perms: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Utterance-averaged Selective Risk Control (clipped [0,1] conditional uWER via Betting-FST).
    Targets E[min(D/N, 1) | A=1] <= alpha instead of length-weighted corpus WER.
    """
    w_clip = np.minimum(D_cal / np.maximum(N_cal, 1.0), 1.0)
    selected = math.inf
    steps_passed = 0
    for k, lam in enumerate(lambda_seq):
        A = (s_cal >= lam).astype(np.float64)
        # Linearized conditional clipped utterance WER: (w_clip - alpha) * A in [-alpha, 1 - alpha]
        Z_u = (w_clip - alpha) * A
        pval, _ = betting_pvalue(Z_u, a_max=alpha, b_max=1.0 - alpha, n_perms=n_perms, seed=seed + 500 + k)
        if pval <= delta:
            selected = float(lam)
            steps_passed = k + 1
        else:
            break
    return {
        "method": "Utterance-Averaged SCRC (Clipped)",
        "lambda_hat": selected,
        "H_max": 10**9,
        "steps_passed": steps_passed,
    }


def calibrate_nonmonotone_crc(
    s_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    lambda_seq: np.ndarray,
    alpha: float,
) -> Dict[str, Any]:
    """Non-Monotone CRC (Al-Dirawi et al., 2026 style):
    Applies monotone upper-envelope surrogate L_tilde_i(lam) = max_{lam' >= lam} min(D_i/N_i, 1) A_{lam'}(x_i)
    for unconditional [0,1] risk control (equivalent to CRC on nested rules, plus conditional plug-in check).
    """
    n = float(len(s_cal))
    w_clip = np.minimum(D_cal / np.maximum(N_cal, 1.0), 1.0)
    cands = np.sort(np.unique(np.concatenate([lambda_seq, [float(np.min(s_cal)) - 1e-6]])))[::-1]
    # Running max over lam' >= lam (which is prefix max as cands goes high -> low)
    running_max = np.zeros_like(w_clip)
    selected = math.inf
    for lam in cands:
        cur = w_clip * (s_cal >= lam).astype(np.float64)
        running_max = np.maximum(running_max, cur)
        r_hat = float(np.mean(running_max))
        if ((n / (n + 1.0)) * r_hat + (1.0 / (n + 1.0))) <= alpha:
            selected = float(lam)
    return {
        "method": "Non-Monotone CRC (Al-Dirawi '26)",
        "lambda_hat": selected,
        "H_max": 10**9,
    }


def calibrate_sgr_clopper_pearson(
    s_cal: np.ndarray,
    Y_slu_cal: np.ndarray,
    lambda_seq: np.ndarray,
    alpha_slu: float,
    delta: float = 0.05,
    mode: str = "fst",
) -> Dict[str, Any]:
    """Geifman & El-Yaniv (2017) Selective Guaranteed Risk (exact Clopper-Pearson binomial test)."""
    M = max(1, len(lambda_seq))
    d_eff = delta if mode == "fst" else (delta / float(M))
    selected = math.inf
    steps_passed = 0
    for k, lam in enumerate(lambda_seq):
        A = (s_cal >= lam)
        m_acc = int(np.sum(A))
        k_err = int(np.sum(Y_slu_cal[A]))
        pval = exact_clopper_pearson_pvalue(k_err, m_acc, alpha_slu)
        if mode == "fst":
            if pval <= d_eff:
                selected = float(lam)
                steps_passed = k + 1
            else:
                break
        else:
            if pval <= d_eff:
                selected = float(lam)
                steps_passed += 1
    return {
        "method": "SGR Binary SLU (Clopper-Pearson)",
        "lambda_hat": selected,
        "H_max": 10**9,
        "steps_passed": steps_passed,
    }


def calibrate_joint_sw_src_asr_slu(
    s_joint_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    H_cal: np.ndarray,
    Y_slu_cal: np.ndarray,
    lambda_seq: np.ndarray,
    H_max: int,
    N_max: int,
    alpha_wer: float,
    alpha_slu: float,
    delta: float = 0.05,
    n_perms: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Theorem 3 Part 2: Joint Cascaded ASR+SLU SW-SRC (Betting-FST + Exact Clopper-Pearson)."""
    delta_wer = 0.5 * delta
    delta_slu = 0.5 * delta
    a_max = alpha_wer * float(N_max)
    b_max = float(max(N_max, H_max))
    gated = H_cal <= H_max

    selected = math.inf
    steps_passed = 0
    for k, lam in enumerate(lambda_seq):
        A_bool = (s_joint_cal >= lam) & gated
        A = A_bool.astype(np.float64)
        Z = (D_cal - alpha_wer * N_cal) * A
        p_wer, _ = betting_pvalue(Z, a_max, b_max, n_perms=n_perms, seed=seed + 2000 + k)
        m_acc = int(np.sum(A_bool))
        k_err = int(np.sum(Y_slu_cal[A_bool]))
        p_slu = exact_clopper_pearson_pvalue(k_err, m_acc, alpha_slu)
        if (p_wer <= delta_wer) and (p_slu <= delta_slu):
            selected = float(lam)
            steps_passed = k + 1
        else:
            break

    return {
        "method": "Joint SW-SRC (ASR+SLU)",
        "lambda_hat": selected,
        "H_max": int(H_max),
        "steps_passed": steps_passed,
        "grid_len": len(lambda_seq),
    }


# ---------------------------------------------------------------------------
# 7. Speaker-Clustered Block Bootstrap on Fixed Held-Out Test Set
# ---------------------------------------------------------------------------

def speaker_clustered_bootstrap(
    D: np.ndarray,
    N: np.ndarray,
    A: np.ndarray,
    speakers: Sequence[Any],
    n_boot: int = 1000,
    seed: int = 42,
    Y_slu: Optional[np.ndarray] = None,
    A_compare: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Cluster-level block bootstrap over unique speakers on a fixed held-out test set.

    Returns point estimates and 95% percentile CIs for cWER, word_coverage, utt_coverage,
    (optionally slu_err), and (if A_compare is given) paired delta_word_coverage = cov(A) - cov(A_compare).
    """
    D = np.asarray(D, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    A_bin = (np.asarray(A) > 0.5).astype(np.float64)
    A_cmp = (np.asarray(A_compare) > 0.5).astype(np.float64) if A_compare is not None else None
    Y_arr = np.asarray(Y_slu, dtype=np.float64) if Y_slu is not None else None

    spk_to_idx: Dict[Any, List[int]] = {}
    for i, s in enumerate(speakers):
        spk_to_idx.setdefault(s, []).append(i)
    spk_keys = list(spk_to_idx.keys())
    G = len(spk_keys)

    # Pre-aggregate sufficient statistics per speaker cluster for ultra-fast vectorized bootstrap!
    tot_N_g = np.zeros(G, dtype=np.float64)
    tot_cnt_g = np.zeros(G, dtype=np.float64)
    acc_D_g = np.zeros(G, dtype=np.float64)
    acc_N_g = np.zeros(G, dtype=np.float64)
    acc_cnt_g = np.zeros(G, dtype=np.float64)
    acc_slu_g = np.zeros(G, dtype=np.float64)
    cmp_N_g = np.zeros(G, dtype=np.float64)

    for g, k in enumerate(spk_keys):
        idx = spk_to_idx[k]
        tot_N_g[g] = float(np.sum(N[idx]))
        tot_cnt_g[g] = float(len(idx))
        acc_D_g[g] = float(np.sum(D[idx] * A_bin[idx]))
        acc_N_g[g] = float(np.sum(N[idx] * A_bin[idx]))
        acc_cnt_g[g] = float(np.sum(A_bin[idx]))
        if Y_arr is not None:
            acc_slu_g[g] = float(np.sum(Y_arr[idx] * A_bin[idx]))
        if A_cmp is not None:
            cmp_N_g[g] = float(np.sum(N[idx] * A_cmp[idx]))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, G, size=(n_boot, G))

    b_tot_N = tot_N_g[draws].sum(axis=1)
    b_tot_cnt = tot_cnt_g[draws].sum(axis=1)
    b_acc_D = acc_D_g[draws].sum(axis=1)
    b_acc_N = acc_N_g[draws].sum(axis=1)
    b_acc_cnt = acc_cnt_g[draws].sum(axis=1)

    b_cwer = np.where(b_acc_N > 0, b_acc_D / np.maximum(b_acc_N, 1e-12), 0.0)
    b_wcov = np.where(b_tot_N > 0, b_acc_N / np.maximum(b_tot_N, 1e-12), 0.0)
    b_ucov = np.where(b_tot_cnt > 0, b_acc_cnt / np.maximum(b_tot_cnt, 1e-12), 0.0)

    point = compute_corpus_metrics(D, N, A_bin, Y_slu=Y_arr)
    res: Dict[str, Any] = {
        "n_speakers": G,
        "n_boot": n_boot,
        "cwer": point["cwer"],
        "cwer_ci95": [float(np.percentile(b_cwer, 2.5)), float(np.percentile(b_cwer, 97.5))],
        "word_coverage": point["word_coverage"],
        "word_coverage_ci95": [float(np.percentile(b_wcov, 2.5)), float(np.percentile(b_wcov, 97.5))],
        "utt_coverage": point["utt_coverage"],
        "utt_coverage_ci95": [float(np.percentile(b_ucov, 2.5)), float(np.percentile(b_ucov, 97.5))],
        "uwer": point["uwer"],
        "uwer_clip": point["uwer_clip"],
    }
    if Y_arr is not None:
        b_acc_slu = acc_slu_g[draws].sum(axis=1)
        b_slu = np.where(b_acc_cnt > 0, b_acc_slu / np.maximum(b_acc_cnt, 1e-12), 0.0)
        res["slu_err"] = point["slu_err"]
        res["slu_err_ci95"] = [float(np.percentile(b_slu, 2.5)), float(np.percentile(b_slu, 97.5))]

    if A_cmp is not None:
        b_cmp_N = cmp_N_g[draws].sum(axis=1)
        b_cmp_wcov = np.where(b_tot_N > 0, b_cmp_N / np.maximum(b_tot_N, 1e-12), 0.0)
        b_diff = b_wcov - b_cmp_wcov
        pt_cmp = float(np.sum(N * A_cmp) / max(np.sum(N), 1e-12))
        res["delta_word_coverage"] = float(point["word_coverage"] - pt_cmp)
        res["delta_word_coverage_ci95"] = [
            float(np.percentile(b_diff, 2.5)),
            float(np.percentile(b_diff, 97.5)),
        ]
        res["delta_p_value_gt0"] = float(np.mean(b_diff <= 0.0))
    return res
