"""Batched real ASR decoding on Apple MPS / CUDA / CPU for Whisper and Wav2Vec2 models.

Extracts exact post-normalization transcripts, unit-cost word Levenshtein (D, N, H),
and the full 11-dimensional observable acoustic + decoding feature vector phi(x).
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from transformers import (
    AutoProcessor,
    Wav2Vec2ForCTC,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

from src.sw_src_core import (
    build_feature_row,
    extract_waveform_features,
    normalize_text,
    word_levenshtein,
)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def add_awgn(wav: np.ndarray, snr_label: str, seed: int) -> np.ndarray:
    """Add deterministic AWGN at specified SNR ('clean', '15dB', '10dB', '5dB')."""
    wav = np.asarray(wav, dtype=np.float32)
    if snr_label == "clean":
        return wav.copy()
    snr_db = float(snr_label.replace("dB", ""))
    sig_pow = float(np.mean(wav.astype(np.float64) ** 2))
    if sig_pow <= 1e-12:
        return wav.copy()
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, np.sqrt(noise_pow), size=wav.shape).astype(np.float32)
    return wav + noise


def _decode_whisper_batch(
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    wavs: List[np.ndarray],
    device: torch.device,
    use_fp16: bool,
    max_new_tokens: int = 224,
) -> List[Dict[str, Any]]:
    inputs = processor(
        wavs,
        sampling_rate=16000,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
    )
    input_features = inputs.input_features.to(device)
    if use_fp16:
        input_features = input_features.to(torch.float16)

    with torch.no_grad():
        gen_out = model.generate(
            input_features,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

    sequences = gen_out.sequences.cpu()  # (B, prompt_len + T_gen)
    scores = gen_out.scores              # tuple of T_gen tensors of shape (B, V)
    T_gen = len(scores)
    B = sequences.shape[0]
    prompt_len = sequences.shape[1] - T_gen
    eos_id = processor.tokenizer.eos_token_id
    pad_id = processor.tokenizer.pad_token_id
    special_ids = set(processor.tokenizer.all_special_ids)

    # Pre-compute per-step log-probs & entropies on CPU/GPU cleanly in float32
    tok_lp_mat = np.zeros((B, T_gen), dtype=np.float64)
    ent_mat = np.zeros((B, T_gen), dtype=np.float64)
    gen_tok_mat = sequences[:, prompt_len:].numpy()  # (B, T_gen)

    for t in range(T_gen):
        logits_t = scores[t].float()  # (B, V) on device
        # Replace -inf with large negative to avoid NaNs in p * log p
        log_p = torch.log_softmax(logits_t, dim=-1)
        p = torch.exp(log_p)
        # Safe entropy: 0 * (-inf) -> 0
        ent_t = -torch.sum(torch.where(p > 0, p * log_p, torch.zeros_like(p)), dim=-1)
        tok_ids_t = torch.from_numpy(gen_tok_mat[:, t]).to(logits_t.device).unsqueeze(1)
        chosen_lp = log_p.gather(1, tok_ids_t).squeeze(1)
        tok_lp_mat[:, t] = chosen_lp.cpu().numpy()
        ent_mat[:, t] = ent_t.cpu().numpy()

    texts = processor.batch_decode(sequences, skip_special_tokens=True)

    results = []
    for b in range(B):
        valid_lps = []
        valid_ents = []
        for t in range(T_gen):
            tid = int(gen_tok_mat[b, t])
            if tid == eos_id:
                break
            if tid == pad_id or tid in special_ids:
                continue
            lp_val = float(tok_lp_mat[b, t])
            if np.isfinite(lp_val):
                valid_lps.append(lp_val)
            ent_val = float(ent_mat[b, t])
            if np.isfinite(ent_val):
                valid_ents.append(ent_val)

        if valid_lps:
            avg_lp = float(np.mean(valid_lps))
            min_lp = float(np.min(valid_lps))
            std_lp = float(np.std(valid_lps))
        else:
            avg_lp, min_lp, std_lp = -10.0, -10.0, 0.0
        dec_ent = float(np.mean(valid_ents)) if valid_ents else 5.0

        results.append({
            "hyp_raw": texts[b].strip(),
            "avg_logprob": avg_lp,
            "min_tok_logprob": min_lp,
            "std_tok_logprob": std_lp,
            "decoder_entropy": dec_ent,
            "n_gen_tokens": len(valid_lps),
        })
    return results


def _decode_wav2vec2_batch(
    model: Wav2Vec2ForCTC,
    processor: AutoProcessor,
    wavs: List[np.ndarray],
    device: torch.device,
) -> List[Dict[str, Any]]:
    inputs = processor(
        wavs,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
    )
    input_values = inputs.input_values.to(device)
    attention_mask = inputs.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    with torch.no_grad():
        logits = model(input_values, attention_mask=attention_mask).logits.float()
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        frame_ent = -torch.sum(torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs)), dim=-1)
        max_lp, pred_ids = torch.max(log_probs, dim=-1)

    if attention_mask is not None:
        out_lens = model._get_feat_extract_output_lengths(attention_mask.sum(dim=-1)).cpu().numpy()
    else:
        out_lens = np.full(logits.shape[0], logits.shape[1], dtype=int)

    pred_ids_cpu = pred_ids.cpu()
    max_lp_np = max_lp.cpu().numpy()
    frame_ent_np = frame_ent.cpu().numpy()

    results = []
    for b in range(len(wavs)):
        L = max(1, min(int(out_lens[b]), logits.shape[1]))
        hyp = processor.decode(pred_ids_cpu[b, :L]).strip()
        lps = max_lp_np[b, :L]
        ents = frame_ent_np[b, :L]
        results.append({
            "hyp_raw": hyp,
            "avg_logprob": float(np.mean(lps)),
            "min_tok_logprob": float(np.percentile(lps, 5)),
            "std_tok_logprob": float(np.std(lps)),
            "decoder_entropy": float(np.mean(ents)),
            "n_gen_tokens": int(L),
        })
    return results


def decode_dataset_with_model(
    model_id: str,
    samples: Sequence[Dict[str, Any]],
    wavs: Sequence[np.ndarray],
    cache_path: Optional[Path] = None,
    batch_size: int = 16,
    max_new_tokens: int = 224,
) -> List[Dict[str, Any]]:
    """Decode all waveforms with a Whisper or Wav2Vec2 model and return structured records.

    Caches results to cache_path if provided so downstream analyses are reproducible & fast.
    """
    if cache_path is not None and cache_path.exists():
        with open(cache_path, "r") as f:
            cached = json.load(f)
        if len(cached) == len(samples):
            print(f"[CACHE HIT] Loaded {len(cached)} records for {model_id} from {cache_path.name}")
            return cached

    t0 = time.time()
    device = get_device()
    is_whisper = "whisper" in model_id.lower()
    use_fp16 = is_whisper and (device.type in ("cuda", "mps"))

    print(f"[DECODE] Loading {model_id} on {device} (fp16={use_fp16}, batch_size={batch_size})...")
    if is_whisper:
        processor = WhisperProcessor.from_pretrained(model_id)
        dtype = torch.float16 if use_fp16 else torch.float32
        model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype).to(device)
        model.eval()
    else:
        processor = AutoProcessor.from_pretrained(model_id)
        model = Wav2Vec2ForCTC.from_pretrained(model_id).to(device)
        model.eval()

    records: List[Optional[Dict[str, Any]]] = [None] * len(samples)
    n_tot = len(samples)
    # Sort Wav2Vec2 indices by waveform length to avoid excessive zero-padding on MPS
    if not is_whisper:
        order_indices = sorted(range(n_tot), key=lambda i: len(wavs[i]))
    else:
        order_indices = list(range(n_tot))

    # Build dynamic batches: shrink batch_size on long Wav2Vec2 clips to prevent MPS attention OOM
    batches: List[List[int]] = []
    if is_whisper:
        for start in range(0, n_tot, batch_size):
            batches.append(order_indices[start : min(n_tot, start + batch_size)])
    else:
        pos = 0
        while pos < n_tot:
            max_len_cur = len(wavs[order_indices[min(n_tot - 1, pos + 7)]])
            if len(wavs[order_indices[pos]]) > 16000 * 16:
                bs_cur = 1
            elif max_len_cur > 16000 * 10:
                bs_cur = 2
            else:
                bs_cur = min(batch_size, 8)
            batches.append(order_indices[pos : min(n_tot, pos + bs_cur)])
            pos += bs_cur

    done = 0
    for b_num, batch_idx in enumerate(batches):
        batch_wavs = [wavs[i] for i in batch_idx]
        if is_whisper:
            dec_list = _decode_whisper_batch(
                model, processor, batch_wavs, device, use_fp16=use_fp16, max_new_tokens=max_new_tokens
            )
        else:
            dec_list = _decode_wav2vec2_batch(model, processor, batch_wavs, device)
            if device.type == "mps" and len(batch_wavs[-1]) > 16000 * 11:
                torch.mps.empty_cache()

        for offset, dec in enumerate(dec_list):
            idx = batch_idx[offset]
            meta = samples[idx]
            ref_words = normalize_text(meta["ref_text"])
            hyp_words = normalize_text(dec["hyp_raw"])
            D, N, H = word_levenshtein(ref_words, hyp_words)
            dur, rms_db, snr_proxy = extract_waveform_features(wavs[idx], sr=16000)
            feats = build_feature_row(
                avg_logprob=dec["avg_logprob"],
                min_tok_logprob=dec["min_tok_logprob"],
                std_tok_logprob=dec["std_tok_logprob"],
                decoder_entropy=dec["decoder_entropy"],
                audio_duration=dur,
                rms_energy_db=rms_db,
                snr_proxy_db=snr_proxy,
                hyp_words=hyp_words,
            )
            rec = {
                "utt_id": meta["utt_id"],
                "speaker_id": meta["speaker_id"],
                "subset": meta.get("subset", ""),
                "snr_label": meta.get("snr_label", "clean"),
                "ref_text": meta["ref_text"],
                "hyp_text": " ".join(hyp_words),
                "hyp_raw": dec["hyp_raw"],
                "D": int(D),
                "N": int(N),
                "H": int(H),
                "avg_logprob": float(dec["avg_logprob"]),
                "decoder_entropy": float(dec["decoder_entropy"]),
                "features": feats,
            }
            if "intent_class" in meta:
                rec["intent_class"] = int(meta["intent_class"])
            if "accent" in meta:
                rec["accent"] = meta["accent"]
            records[idx] = rec

        done += len(batch_idx)
        if ((b_num + 1) % 10 == 0) or (done == n_tot):
            elapsed = time.time() - t0
            print(f"  [{model_id}] {done}/{n_tot} utterances decoded ({elapsed:.1f}s)")

    # Free GPU/MPS memory cleanly before next model
    del model
    del processor
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(records, f)
    return records
