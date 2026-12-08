"""Agent 2: 3-Channel Calibrated AnomalyAgent with Benign-Burst Suppression.

Channels:
1. Past-only rolling Median/MAD metric drift + explicit heartbeat silence / pod-drop score.
2. Multivariate IsolationForest (SimpleImputer + RobustScaler) + explicit Benign-Burst Gate.
3. Order-1 Markov bigram sequence model (Laplace-smoothed NLL + entity lifecycle duration score).

Calibration & Fusion:
- Each channel threshold is calibrated against clean baseline empirical quantiles with a strict
  positive floor (`threshold > 0.0`) so a zero score can never cause 100% FPR.
- Channels fuse via Noisy-OR (`1 - prod(1 - c_i)`) against the false-alarm budget `alpha`.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from backend.agents.baseline import StaticZScoreBaseline, _opt_float, _parse_sample_ids
from backend.schemas import AnomalyCategory, AnomalyFinding

logger = logging.getLogger(__name__)

# Candidate numeric columns for Channel 1 rolling MAD (missing columns are gracefully skipped)
CH1_METRIC_FLOORS: dict[str, float] = {
    "error_rate": 0.025,
    "warn_rate": 0.08,
    "p95_latency_ms": 20.0,
    "cpu_mean_pct": 5.0,
    "mem_mean_pct": 4.0,
    "timeout_or_restart_count": 1.0,
    "unseen_template_count": 1.0,
    "cpu_throttled_ratio": 0.05,
    "istio_error_rate": 0.015,
    "istio_mean_latency_ms": 15.0,
    "trace_error_count": 2.0,
}

# Continuous baseline-dependent columns converted to strictly past-only upward excess for IsolationForest
# so lightweight healthy services (e.g. Redis at 4ms) are never flagged merely for differing from heavy services.
IFOREST_EXCESS_COLS: set[str] = {
    "p95_latency_ms",
    "cpu_mean_pct",
    "mem_mean_pct",
    "template_entropy",
    "istio_mean_latency_ms",
}

# Multivariate feature subset for Channel 2 IsolationForest (excludes raw log_volume alone so
# benign traffic spikes don't distort IF without accompanying error/latency/entropy shifts)
IFOREST_CANDIDATE_COLS: list[str] = [
    "error_rate",
    "warn_rate",
    "timeout_or_restart_count",
    "p95_latency_ms",
    "cpu_mean_pct",
    "mem_mean_pct",
    "template_entropy",
    "unseen_template_count",
    "consecutive_silent_mins",
    "cpu_throttled_ratio",
    "istio_error_rate",
    "istio_mean_latency_ms",
    "trace_error_count",
]


def _sigmoid_calibrate(raw_score: float, median_val: float, threshold_val: float) -> float:
    """Map a raw non-negative channel score into `[0, 1]` calibrated around `(median_val, threshold_val)`.

    At `raw_score <= median_val`, returns near `0.02`.
    At `raw_score == threshold_val`, returns `~0.60`.
    Strongly above `threshold_val`, saturates smoothly toward `0.99`.
    """
    if math.isnan(raw_score) or raw_score <= 0.0:
        return 0.0
    denom = max(threshold_val - median_val, 1e-3)
    # Linear normalized excess: 0 at median, 1 at threshold
    norm = (raw_score - median_val) / denom
    # Logistic centered at norm=0.92 with slope 3.2 -> norm=0 -> 0.05, norm=1.0 -> 0.56, norm=2.0 -> 0.97
    logit = 3.2 * (norm - 0.92)
    logit = max(-20.0, min(20.0, logit))
    prob = 1.0 / (1.0 + math.exp(-logit))
    return round(min(0.995, max(0.0, prob)), 4)


class Order1MarkovSequenceScorer:
    """Order-1 Markov bigram transition + entity lifecycle duration scorer (Channel 3)."""

    START_TOKEN = "<START>"
    END_TOKEN = "<END>"

    def __init__(self, laplace_alpha: float = 1.0) -> None:
        self.laplace_alpha = laplace_alpha
        self.bigram_counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.unigram_totals: Counter[str] = Counter()
        self.vocab: set[str] = set()
        self._log_probs: dict[tuple[str, str], float] = {}
        self._unseen_log_prob: dict[str, float] = {}
        self._default_unseen_log_prob: float = 0.0
        self.duration_median: float | None = None
        self.duration_mad: float | None = None
        self.length_median: float | None = None
        self.length_mad: float | None = None
        self.nll_median: float = 0.0
        self.nll_mad: float = 0.5
        self.is_fitted: bool = False

    def _build_log_prob_cache(self) -> None:
        vocab_size = max(len(self.vocab), 1)
        alpha = self.laplace_alpha
        self._log_probs = {}
        self._unseen_log_prob = {}
        self._default_unseen_log_prob = -math.log(max(1.0 / vocab_size, 1e-12))
        for a, total in self.unigram_totals.items():
            denom = total + alpha * vocab_size
            self._unseen_log_prob[a] = -math.log(max(alpha / denom, 1e-12))
            for b, c_ab in self.bigram_counts[a].items():
                self._log_probs[(a, b)] = -math.log(max((c_ab + alpha) / denom, 1e-12))

    def fit(self, sessions_df: pd.DataFrame) -> "Order1MarkovSequenceScorer":
        """Fit Markov bigram table and clean lifecycle duration statistics on baseline sessions."""
        self.bigram_counts = defaultdict(Counter)
        self.unigram_totals = Counter()
        self.vocab = {self.END_TOKEN}

        if sessions_df.empty:
            self.is_fitted = False
            return self

        parsed_seqs: list[list[str]] = []
        durations_full: list[float] = []
        lengths_full: list[float] = []

        start_tok = self.START_TOKEN
        end_tok = self.END_TOKEN
        bigrams = self.bigram_counts
        unigrams = self.unigram_totals
        vocab = self.vocab
        loads = json.loads

        for row in sessions_df.itertuples(index=False):
            raw_seq = getattr(row, "template_sequence", "[]")
            seq = loads(raw_seq) if isinstance(raw_seq, str) else list(raw_seq)
            if not seq:
                continue
            s_seq = [str(t) for t in seq]
            parsed_seqs.append(s_seq)
            prev = start_tok
            for tok in s_seq:
                bigrams[prev][tok] += 1
                unigrams[prev] += 1
                vocab.add(tok)
                prev = tok
            bigrams[prev][end_tok] += 1
            unigrams[prev] += 1

            ev_cnt = int(getattr(row, "event_count", len(s_seq)))
            dur = float(getattr(row, "duration_sec", 0.0))
            if ev_cnt >= 5:
                durations_full.append(dur)
                lengths_full.append(float(ev_cnt))

        if not parsed_seqs:
            self.is_fitted = False
            return self

        self._build_log_prob_cache()

        # Compute clean baseline NLL distribution
        nlls = [self._sequence_nll(s)[0] for s in parsed_seqs]
        self.nll_median = float(np.median(nlls))
        self.nll_mad = max(float(np.median(np.abs(np.array(nlls) - self.nll_median))), 0.05)

        if durations_full:
            d_arr = np.array(durations_full, dtype=float)
            self.duration_median = float(np.median(d_arr))
            self.duration_mad = max(float(np.median(np.abs(d_arr - self.duration_median))), 0.5)
        if lengths_full:
            l_arr = np.array(lengths_full, dtype=float)
            self.length_median = float(np.median(l_arr))
            self.length_mad = max(float(np.median(np.abs(l_arr - self.length_median))), 1.0)

        self.is_fitted = True
        return self

    def _sequence_nll(self, seq: list[str]) -> tuple[float, float]:
        """Return `(mean_negative_log_likelihood, unseen_transition_ratio)` for a template sequence."""
        if not seq:
            return 0.0, 0.0
        if not getattr(self, "_log_probs", None) and self.unigram_totals:
            self._build_log_prob_cache()
        get_lp = self._log_probs.get
        get_unseen = self._unseen_log_prob.get
        default_u = self._default_unseen_log_prob

        nll_sum = 0.0
        unseen_cnt = 0
        prev = self.START_TOKEN
        for tok in seq:
            lp = get_lp((prev, tok))
            if lp is None:
                unseen_cnt += 1
                lp = get_unseen(prev, default_u)
            nll_sum += lp
            prev = tok
        lp_end = get_lp((prev, self.END_TOKEN))
        if lp_end is None:
            unseen_cnt += 1
            lp_end = get_unseen(prev, default_u)
        nll_sum += lp_end
        steps = len(seq) + 1
        return nll_sum / steps, unseen_cnt / steps

    def score_sessions(self, sessions_df: pd.DataFrame) -> pd.DataFrame:
        """Score every entity session returning NLL, unseen ratio, duration z-score, and combined raw score."""
        if sessions_df.empty:
            return pd.DataFrame(
                columns=[
                    "entity_id",
                    "window_index",
                    "service",
                    "markov_nll",
                    "unseen_transition_ratio",
                    "duration_z",
                    "sequence_raw_score",
                    "sample_log_ids",
                ]
            )

        parsed_rows: list[tuple[Any, list[str], int, float]] = []
        raw_nlls: list[float] = []
        unseen_ratios: list[float] = []
        for row in sessions_df.itertuples(index=False):
            raw_seq = getattr(row, "template_sequence", "[]")
            seq = [str(t) for t in (json.loads(raw_seq) if isinstance(raw_seq, str) else list(raw_seq))]
            ev_cnt = int(getattr(row, "event_count", len(seq)))
            dur = float(getattr(row, "duration_sec", 0.0))
            parsed_rows.append((row, seq, ev_cnt, dur))
            if self.is_fitted and seq:
                nll, unseen_ratio = self._sequence_nll(seq)
                raw_nlls.append(nll)
                unseen_ratios.append(unseen_ratio)
            else:
                raw_nlls.append(0.0)
                unseen_ratios.append(0.0)

        # Detect independent Drain3 cluster-ID namespace mismatch across a batch (>=10 non-empty sessions
        # where >=50% median transitions are unseen because template IDs were numbered by a different miner).
        non_empty_unseen = [u for (_, s, _, _), u in zip(parsed_rows, unseen_ratios) if s]
        namespace_mismatch = len(non_empty_unseen) >= 10 and float(np.median(non_empty_unseen)) >= 0.50
        batch_nll_med = self.nll_median
        batch_nll_mad = self.nll_mad
        if namespace_mismatch:
            non_empty_nlls = np.array([n for (_, s, _, _), n in zip(parsed_rows, raw_nlls) if s], dtype=float)
            batch_nll_med = float(np.median(non_empty_nlls))
            batch_nll_mad = max(float(np.median(np.abs(non_empty_nlls - batch_nll_med))), 0.20)

        rows: list[dict[str, Any]] = []
        for (row, seq, ev_cnt, dur), nll, unseen_ratio in zip(parsed_rows, raw_nlls, unseen_ratios):
            if not self.is_fitted or not seq:
                rows.append(
                    {
                        "entity_id": str(row.entity_id),
                        "window_index": int(row.window_index),
                        "service": str(row.service),
                        "markov_nll": 0.0,
                        "unseen_transition_ratio": 0.0,
                        "duration_z": 0.0,
                        "sequence_raw_score": 0.0,
                        "sample_log_ids": getattr(row, "sample_log_ids", "[]"),
                    }
                )
                continue

            if namespace_mismatch:
                nll_z = max(0.0, (nll - batch_nll_med) / max(1.4826 * batch_nll_mad, 0.25))
                unseen_boost = 0.0
            else:
                nll_z = max(0.0, (nll - self.nll_median) / max(1.4826 * self.nll_mad, 0.15))
                unseen_boost = unseen_ratio * 8.0 if ev_cnt >= 5 else unseen_ratio * 3.0

            dur_z = 0.0
            if self.duration_median is not None and self.duration_mad is not None and ev_cnt >= 5:
                # Upward lifecycle delay (e.g., slow/hanging VM spawn/teardown in OpenStack)
                dur_z = max(0.0, (dur - self.duration_median) / max(1.4826 * self.duration_mad, 1.0))

            combined = max(nll_z + unseen_boost, dur_z)
            rows.append(
                {
                    "entity_id": str(row.entity_id),
                    "window_index": int(row.window_index),
                    "service": str(row.service),
                    "markov_nll": round(nll, 4),
                    "unseen_transition_ratio": round(unseen_ratio, 4),
                    "duration_z": round(dur_z, 4),
                    "sequence_raw_score": round(combined, 4),
                    "sample_log_ids": getattr(row, "sample_log_ids", "[]"),
                }
            )
        return pd.DataFrame(rows)


def _past_rolling_median_mad(
    arr: np.ndarray,
    w_arr: np.ndarray,
    history: int,
    min_history: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized strictly past-only rolling median and MAD with monotonic segment resets."""
    n = len(arr)
    med_out = np.full(n, np.nan, dtype=float)
    mad_out = np.full(n, np.nan, dtype=float)
    if n == 0:
        return med_out, mad_out

    # Identify segment boundaries where window_index resets (e.g., concatenated splits)
    breaks = np.where(w_arr[1:] <= w_arr[:-1])[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [n]))

    for s, e in zip(starts, ends):
        seg = arr[s:e]
        L = len(seg)
        if L <= min_history:
            continue

        # Prefix positions [min_history .. min(L, history))
        prefix_end = min(L, history)
        for pos in range(min_history, prefix_end):
            past = seg[:pos]
            valid = past[~np.isnan(past)]
            if len(valid) >= min_history:
                m = float(np.median(valid))
                med_out[s + pos] = m
                mad_out[s + pos] = float(np.median(np.abs(valid - m)))

        if L > history:
            windows = np.lib.stride_tricks.sliding_window_view(seg[:-1], history)
            # windows[k] corresponds to seg[k : k + history] -> past window for pos = k + history
            if not np.isnan(seg).any():
                meds = np.median(windows, axis=1)
                mads = np.median(np.abs(windows - meds[:, None]), axis=1)
                med_out[s + history : e] = meds
                mad_out[s + history : e] = mads
            else:
                valid_cnt = np.sum(~np.isnan(windows), axis=1)
                ok = valid_cnt >= min_history
                if np.any(ok):
                    sub_w = windows[ok]
                    meds = np.nanmedian(sub_w, axis=1)
                    mads = np.nanmedian(np.abs(sub_w - meds[:, None]), axis=1)
                    out_slice_med = med_out[s + history : e]
                    out_slice_mad = mad_out[s + history : e]
                    out_slice_med[ok] = meds
                    out_slice_mad[ok] = mads

    return med_out, mad_out


class AnomalyAgent:
    """Agent 2: 3-Channel calibrated anomaly detector with benign-burst suppression."""

    def __init__(
        self,
        alpha: float = 0.02,
        history: int = 30,
        min_history: int = 6,
        n_estimators: int = 100,
        random_state: int = 42,
        enable_benign_gate: bool = True,
    ) -> None:
        self.alpha = alpha
        self.history = history
        self.min_history = min_history
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.enable_benign_gate = enable_benign_gate

        self.iforest_cols: list[str] = []
        self.iforest_pipeline: Pipeline | None = None
        self.markov_scorer = Order1MarkovSequenceScorer()
        self.baseline = StaticZScoreBaseline(history=history, min_history=min_history)

        # Calibrated clean-baseline thresholds (strictly > 0.0!)
        self.ch1_median: float = 0.4
        self.ch1_threshold: float = 3.8
        self.ch2_median: float = 0.0
        self.ch2_threshold: float = 0.08
        self.ch3_median: float = 0.3
        self.ch3_threshold: float = 4.5
        self.entity_threshold: float = 5.0
        self.fused_threshold: float = 0.55
        self.service_baselines: dict[str, dict[str, float]] = {}
        self.is_fitted: bool = False

    def _group_cols(self, df: pd.DataFrame) -> list[str]:
        return ["case_id", "service"] if "case_id" in df.columns else ["service"]

    def _build_iforest_matrix(self, windows_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        """Transform continuous metrics into strictly past-only upward excess per service for IsolationForest."""
        df = windows_df.copy()
        df["_orig_idx"] = np.arange(len(df))
        gcols = self._group_cols(df)
        df = df.sort_values([*gcols, "window_index"]).reset_index(drop=True)

        mat = pd.DataFrame(index=df.index)
        for col in cols:
            if col not in df.columns:
                mat[col] = np.nan
                continue
            vals = pd.to_numeric(df[col], errors="coerce")
            if col not in IFOREST_EXCESS_COLS:
                mat[col] = vals
                continue
            # Strictly past-only rolling median excess (never leaks future or mixes services)
            excess = np.full(len(df), np.nan, dtype=float)
            for _, grp in df.groupby(gcols, sort=False):
                idxs = grp.index.to_numpy()
                arr = vals.iloc[idxs].to_numpy(dtype=float)
                w_arr = grp["window_index"].astype(int).to_numpy()
                meds, _ = _past_rolling_median_mad(arr, w_arr, history=self.history, min_history=3)
                cur_ok = ~np.isnan(arr)
                has_med = cur_ok & ~np.isnan(meds)
                no_med = cur_ok & np.isnan(meds)
                seg_exc = np.full(len(arr), np.nan, dtype=float)
                seg_exc[has_med] = np.maximum(0.0, arr[has_med] - meds[has_med])
                seg_exc[no_med] = 0.0
                excess[idxs] = seg_exc
            mat[col] = excess

        out = pd.DataFrame(index=windows_df.index)
        orig_pos = df["_orig_idx"].to_numpy()
        for col in cols:
            arr_out = np.full(len(windows_df), np.nan, dtype=float)
            arr_out[orig_pos] = mat[col].to_numpy(dtype=float)
            out[col] = arr_out
        return out

    def _compute_ch1_raw_series(self, windows_df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Compute strictly past-only rolling MAD + heartbeat silence score per row.

        Returns `(ch1_raw_score, primary_reason_series, active_silence_flag)` indexed identically to `windows_df`.
        """
        df = windows_df.copy()
        df["_orig_idx"] = np.arange(len(df))
        gcols = self._group_cols(df)
        df = df.sort_values([*gcols, "window_index"]).reset_index(drop=True)

        available_metrics = [c for c in CH1_METRIC_FLOORS if c in df.columns]
        raw_scores = np.zeros(len(df), dtype=float)
        reasons = [""] * len(df)
        active_silence = np.zeros(len(df), dtype=bool)

        for _, grp in df.groupby(gcols, sort=False):
            idxs = grp.index.to_numpy()
            vols = grp["log_volume"].astype(float).to_numpy()
            w_arr = grp["window_index"].astype(int).to_numpy()
            missing_arr = grp["heartbeat_missing"].astype(bool).to_numpy()
            silent_arr = grp["consecutive_silent_mins"].astype(int).to_numpy()

            vol_med, vol_mad = _past_rolling_median_mad(vols, w_arr, self.history, self.min_history)
            seg_best = np.zeros(len(grp), dtype=float)
            seg_reason = np.full(len(grp), "", dtype=object)

            # 1. Explicit heartbeat silence (crashed pod / service stops logging)
            sil_mask = missing_arr & (~np.isnan(vol_med)) & (vol_med >= 2.0)
            if np.any(sil_mask):
                s_vals = silent_arr[sil_mask]
                sil_z = np.where(s_vals == 1, 7.5, np.minimum(18.0, 9.5 + 1.8 * s_vals))
                active_silence[idxs[sil_mask]] = True
                seg_best[sil_mask] = sil_z
                for p in np.where(sil_mask)[0]:
                    seg_reason[p] = f"heartbeat_silence({int(silent_arr[p])}m)"

            # 2. Partial pod-drop / sudden volume collapse (e.g., 1 of 3 replicas killed)
            drop_cand = (~missing_arr) & (~np.isnan(vol_med)) & (vol_med >= 20.0)
            if np.any(drop_cand):
                ratio = np.divide(vols, np.maximum(vol_med, 1.0), where=drop_cand, out=np.ones_like(vols))
                scale_v = np.maximum(1.4826 * np.nan_to_num(vol_mad, nan=0.0), vol_med * 0.08)
                drop_z = np.divide(vol_med - vols, scale_v, where=drop_cand, out=np.zeros_like(vols))
                hit_drop = drop_cand & (ratio <= 0.68) & (drop_z >= 4.0) & (np.minimum(12.0, drop_z) > seg_best)
                if np.any(hit_drop):
                    seg_best[hit_drop] = np.minimum(12.0, drop_z[hit_drop])
                    for p in np.where(hit_drop)[0]:
                        seg_reason[p] = f"volume_drop({ratio[p]:.2f}x)"

            # 3. Past-only rolling Median/MAD across all observed numeric metrics
            for m_name in available_metrics:
                arr = pd.to_numeric(grp[m_name], errors="coerce").to_numpy(dtype=float)
                if np.isnan(arr).all():
                    continue
                med, mad = _past_rolling_median_mad(arr, w_arr, self.history, self.min_history)
                valid = (~np.isnan(arr)) & (~np.isnan(med))
                if not np.any(valid):
                    continue
                scale = np.maximum(1.4826 * np.nan_to_num(mad, nan=0.0), CH1_METRIC_FLOORS[m_name])
                z_arr = np.zeros(len(arr), dtype=float)
                z_arr[valid] = np.maximum(0.0, (arr[valid] - med[valid]) / scale[valid])
                z_cap = np.minimum(15.0, z_arr)
                better = valid & (z_cap > seg_best)
                if np.any(better):
                    seg_best[better] = z_cap[better]
                    for p in np.where(better)[0]:
                        seg_reason[p] = f"{m_name}={arr[p]:.3g} (med={med[p]:.3g}, z={z_arr[p]:.1f})"

            raw_scores[idxs] = seg_best
            for local_i, row_i in enumerate(idxs):
                reasons[row_i] = str(seg_reason[local_i])

        out_scores = pd.Series(0.0, index=windows_df.index, dtype=float)
        out_reasons = pd.Series("", index=windows_df.index, dtype=object)
        out_silence = pd.Series(False, index=windows_df.index, dtype=bool)
        orig_positions = df["_orig_idx"].to_numpy()
        out_scores.iloc[orig_positions] = raw_scores
        out_reasons.iloc[orig_positions] = reasons
        out_silence.iloc[orig_positions] = active_silence
        return out_scores, out_reasons, out_silence

    def _compute_ch3_window_raw(
        self,
        windows_df: pd.DataFrame,
        sessions_df: pd.DataFrame | None = None,
        precomputed_scored_sessions: pd.DataFrame | None = None,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Compute Channel 3 sequence/entropy score per window plus optional scored entity sessions."""
        if precomputed_scored_sessions is not None:
            scored_sessions = precomputed_scored_sessions
        else:
            scored_sessions = (
                self.markov_scorer.score_sessions(sessions_df)
                if (sessions_df is not None and not sessions_df.empty)
                else pd.DataFrame()
            )

        # Map entity-session max raw score onto (service, window_index)
        entity_win_max: dict[tuple[str, int], float] = {}
        if not scored_sessions.empty:
            for r in scored_sessions.itertuples(index=False):
                key = (str(r.service), int(r.window_index))
                val = float(r.sequence_raw_score)
                if val > entity_win_max.get(key, 0.0):
                    entity_win_max[key] = val

        # Also score rolling template entropy shift + unseen template bursts per service
        df = windows_df.copy()
        df["_orig_idx"] = np.arange(len(df))
        df = df.sort_values(["service", "window_index"]).reset_index(drop=True)
        scores = np.zeros(len(df), dtype=float)

        for service, grp in df.groupby("service", sort=False):
            idxs = grp.index.to_numpy()
            ent = grp["template_entropy"].astype(float).to_numpy()
            unseen = grp["unseen_template_count"].astype(float).to_numpy()
            w_idxs = grp["window_index"].astype(int).to_numpy()

            med_e, mad_e = _past_rolling_median_mad(ent, w_idxs, self.history, self.min_history)
            valid = ~np.isnan(med_e)
            ent_z = np.zeros(len(grp), dtype=float)
            if np.any(valid):
                ent_z[valid] = np.abs(ent[valid] - med_e[valid]) / np.maximum(1.4826 * np.nan_to_num(mad_e[valid], nan=0.0), 0.35)
            unseen_boost = np.where(valid, np.minimum(8.0, unseen * 2.2), 0.0)
            ent_score = np.maximum(ent_z, unseen_boost)
            if entity_win_max:
                sess_scores = np.array([entity_win_max.get((str(service), int(w)), 0.0) for w in w_idxs], dtype=float)
                scores[idxs] = np.minimum(15.0, np.maximum(ent_score, sess_scores))
            else:
                scores[idxs] = np.minimum(15.0, ent_score)

        out = pd.Series(0.0, index=windows_df.index, dtype=float)
        out.iloc[df["_orig_idx"].to_numpy()] = scores
        return out, scored_sessions

    def fit(
        self,
        clean_windows_df: pd.DataFrame,
        clean_sessions_df: pd.DataFrame | None = None,
    ) -> "AnomalyAgent":
        """Fit all 3 channels and calibrate thresholds STRICTLY on clean baseline rows."""
        if clean_windows_df.empty:
            self.is_fitted = False
            return self

        # Record per-service clean baseline stats for Benign-Burst Gate
        self.service_baselines = {}
        for svc, grp in clean_windows_df.groupby("service"):
            active = grp[grp["log_volume"] > 0]
            ref = active if not active.empty else grp
            self.service_baselines[str(svc)] = {
                "vol_med": float(ref["log_volume"].median()) if not ref.empty else 0.0,
                "lat_med": float(ref["p95_latency_ms"].dropna().median())
                if "p95_latency_ms" in ref.columns and ref["p95_latency_ms"].notna().any()
                else float("nan"),
                "mem_med": float(ref["mem_mean_pct"].dropna().median())
                if "mem_mean_pct" in ref.columns and ref["mem_mean_pct"].notna().any()
                else float("nan"),
            }

        # 1. Fit Channel 1 empirical quantile calibration
        ch1_raw, _, _ = self._compute_ch1_raw_series(clean_windows_df)
        self.ch1_median = max(0.0, float(np.median(ch1_raw)))
        ch1_q = float(np.quantile(ch1_raw, 1.0 - self.alpha))
        self.ch1_threshold = max(ch1_q, 3.8, self.ch1_median + 1.5)

        # 2. Fit Channel 2 IsolationForest on strictly past-only excess features
        self.iforest_cols = [
            c
            for c in IFOREST_CANDIDATE_COLS
            if c in clean_windows_df.columns and clean_windows_df[c].notna().any()
        ]
        if self.iforest_cols and len(clean_windows_df) >= 10:
            X_clean = self._build_iforest_matrix(clean_windows_df, self.iforest_cols)
            self.iforest_pipeline = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                    (
                        "iforest",
                        IsolationForest(
                            n_estimators=self.n_estimators,
                            contamination="auto",
                            random_state=self.random_state,
                            n_jobs=1,
                        ),
                    ),
                ]
            )
            self.iforest_pipeline.fit(X_clean)
            raw_if = -self.iforest_pipeline.decision_function(X_clean)
            # Shift non-negative relative to 10th percentile so normal points are near 0
            self._if_shift = float(np.quantile(raw_if, 0.10))
            shifted_if = np.maximum(0.0, raw_if - self._if_shift)
            self.ch2_median = float(np.median(shifted_if))
            ch2_q = float(np.quantile(shifted_if, 1.0 - self.alpha))
            self.ch2_threshold = max(ch2_q * 1.15, self.ch2_median + 0.09, 0.09)
        else:
            self.iforest_pipeline = None
            self._if_shift = 0.0
            self.ch2_median = 0.0
            self.ch2_threshold = 0.15

        # 3. Fit Channel 3 Order-1 Markov + lifecycle duration on clean sessions
        clean_scored_sess: pd.DataFrame | None = None
        if clean_sessions_df is not None and not clean_sessions_df.empty:
            self.markov_scorer.fit(clean_sessions_df)
            clean_scored_sess = self.markov_scorer.score_sessions(clean_sessions_df)
            if not clean_scored_sess.empty:
                sess_scores = clean_scored_sess["sequence_raw_score"].to_numpy(dtype=float)
                # Strict >0.0 entity threshold calibrated on clean sessions
                q_ent = float(np.quantile(sess_scores, 1.0 - min(self.alpha, 0.01)))
                self.entity_threshold = max(q_ent * 1.15, 5.0)
        ch3_raw, _ = self._compute_ch3_window_raw(
            clean_windows_df,
            clean_sessions_df,
            precomputed_scored_sessions=clean_scored_sess,
        )
        self.ch3_median = max(0.0, float(np.median(ch3_raw)))
        ch3_q = float(np.quantile(ch3_raw, 1.0 - self.alpha))
        self.ch3_threshold = max(ch3_q, 4.5, self.ch3_median + 1.5)

        # 4. Calibrate Noisy-OR fused threshold on clean baseline (enforce strict floor >= 0.55)
        ch2_raw_clean = self._score_iforest_raw(clean_windows_df)
        fused_clean = [
            1.0
            - (1.0 - _sigmoid_calibrate(float(c1), self.ch1_median, self.ch1_threshold))
            * (1.0 - _sigmoid_calibrate(float(c2), self.ch2_median, self.ch2_threshold))
            * (1.0 - _sigmoid_calibrate(float(c3), self.ch3_median, self.ch3_threshold))
            for c1, c2, c3 in zip(ch1_raw.to_numpy(), ch2_raw_clean, ch3_raw.to_numpy())
        ]
        fused_q = float(np.quantile(fused_clean, 1.0 - self.alpha)) if fused_clean else 0.55
        self.fused_threshold = round(min(0.85, max(0.55, fused_q)), 4)
        self.is_fitted = True
        return self

    def _score_iforest_raw(self, windows_df: pd.DataFrame) -> np.ndarray:
        if self.iforest_pipeline is None or not self.iforest_cols:
            return np.zeros(len(windows_df), dtype=float)
        X = self._build_iforest_matrix(windows_df, self.iforest_cols)
        raw_if = -self.iforest_pipeline.decision_function(X)
        return np.maximum(0.0, raw_if - getattr(self, "_if_shift", 0.0))

    def _is_benign_burst(
        self,
        row: Any,
        past_vol_med: float,
        past_lat_med: float | None,
        past_mem_med: float | None,
    ) -> bool:
        """Explicit Benign-Burst Gate: high healthy INFO volume with stable errors/latency/memory/templates."""
        if not self.enable_benign_gate:
            return False
        svc_base = self.service_baselines.get(str(row.service), {})
        ref_vol = past_vol_med if past_vol_med >= 3.0 else float(svc_base.get("vol_med", 0.0))
        if ref_vol < 3.0:
            return False

        vol = float(row.log_volume)
        if vol < 2.2 * ref_vol:
            return False
        if float(row.error_rate) >= 0.03:
            return False
        if int(row.unseen_template_count) > 0:
            return False
        if int(row.timeout_or_restart_count) > 0:
            return False
        if bool(row.heartbeat_missing):
            return False

        lat = _opt_float(getattr(row, "p95_latency_ms", None))
        ref_lat = past_lat_med if past_lat_med is not None else _opt_float(svc_base.get("lat_med"))
        if lat is not None and ref_lat is not None and lat > max(ref_lat * 1.45, ref_lat + 25.0):
            return False

        mem = _opt_float(getattr(row, "mem_mean_pct", None))
        ref_mem = past_mem_med if past_mem_med is not None else _opt_float(svc_base.get("mem_med"))
        if mem is not None and ref_mem is not None and mem > max(ref_mem + 8.0, 75.0):
            return False

        cpu = _opt_float(getattr(row, "cpu_mean_pct", None))
        if cpu is not None and cpu > 80.0:
            return False

        return True

    def score_entity_sessions(self, sessions_df: pd.DataFrame) -> pd.DataFrame:
        """Return per-entity Markov + lifecycle anomaly predictions (for OpenStack/HDFS/Hadoop evaluation)."""
        scored = self.markov_scorer.score_sessions(sessions_df)
        if scored.empty:
            return scored
        thr = max(self.entity_threshold, 1e-3)
        raw_vals = scored["sequence_raw_score"].to_numpy(dtype=float)
        # Preserve monotonic rank ordering even above threshold so AUROC never collapses on tail ties
        denom = max(thr - self.ch3_median, 1e-3)
        cal_probs: list[float] = []
        for r in raw_vals:
            if r <= 0.0 or math.isnan(float(r)):
                cal_probs.append(0.0)
                continue
            norm = (float(r) - self.ch3_median) / denom
            logit = max(-20.0, min(20.0, 2.2 * (norm - 0.92)))
            p = 1.0 / (1.0 + math.exp(-logit))
            if r > thr:
                # Smoothly compress extreme scores into (p, 0.999999) monotonically
                tail = 0.999999 - 0.05 * math.exp(-max(0.0, float(r) - thr) / max(thr, 1.0))
                p = max(p, min(0.999999, tail))
            cal_probs.append(round(min(0.999999, max(0.0, p)), 6))
        scored["anomaly_score"] = cal_probs
        scored["is_anomalous"] = scored["sequence_raw_score"] >= thr
        return scored

    def score_windows(
        self,
        windows_df: pd.DataFrame,
        sessions_df: pd.DataFrame | None = None,
    ) -> list[AnomalyFinding]:
        """Run all 3 channels + Benign-Burst Gate + Noisy-OR fusion across all windows."""
        if windows_df.empty:
            return []

        # Auto-fit on warmup baseline if invoked ad-hoc on an unseen uploaded dataset
        if not self.is_fitted:
            min_w = int(windows_df["window_index"].min())
            max_w = int(windows_df["window_index"].max())
            warmup_end = min_w + max(6, int((max_w - min_w + 1) * 0.3))
            warmup = windows_df[windows_df["window_index"] <= warmup_end]
            self.fit(warmup if len(warmup) >= 10 else windows_df, clean_sessions_df=sessions_df)

        ch1_raw, ch1_reasons, active_silence = self._compute_ch1_raw_series(windows_df)
        ch2_raw = self._score_iforest_raw(windows_df)
        ch3_raw, _ = self._compute_ch3_window_raw(windows_df, sessions_df)

        # Compute classical baseline triggers for side-by-side comparison
        base_findings = self.baseline.score_dataframe(windows_df)
        base_trigger_map = {(f.window_index, f.service): f.baseline_triggered for f in base_findings}

        # Precompute strictly past-only median volume/latency/mem per (service, window_index) for benign gate
        past_ref: dict[tuple[str, int], tuple[float, float | None, float | None]] = {}
        sorted_df = windows_df.sort_values(["service", "window_index"])
        for svc, grp in sorted_df.groupby("service", sort=False):
            vols = grp["log_volume"].astype(float).to_numpy()
            lats = (
                pd.to_numeric(grp["p95_latency_ms"], errors="coerce").to_numpy(dtype=float)
                if "p95_latency_ms" in grp.columns
                else np.full(len(grp), np.nan)
            )
            mems = (
                pd.to_numeric(grp["mem_mean_pct"], errors="coerce").to_numpy(dtype=float)
                if "mem_mean_pct" in grp.columns
                else np.full(len(grp), np.nan)
            )
            w_idxs = grp["window_index"].astype(int).to_numpy()
            for pos in range(len(grp)):
                if pos >= self.min_history:
                    sl = slice(max(0, pos - self.history), pos)
                    pv = float(np.median(vols[sl]))
                    vl = lats[sl]
                    vl = vl[~np.isnan(vl)]
                    pl = float(np.median(vl)) if len(vl) > 0 else None
                    vm = mems[sl]
                    vm = vm[~np.isnan(vm)]
                    pm = float(np.median(vm)) if len(vm) > 0 else None
                else:
                    pv, pl, pm = 0.0, None, None
                past_ref[(str(svc), int(w_idxs[pos]))] = (pv, pl, pm)

        findings: list[AnomalyFinding] = []
        for idx, row in enumerate(windows_df.itertuples(index=False)):
            svc = str(row.service)
            w_idx = int(row.window_index)
            c1_prob = _sigmoid_calibrate(float(ch1_raw.iloc[idx]), self.ch1_median, self.ch1_threshold)
            if bool(active_silence.iloc[idx]):
                s_mins = int(row.consecutive_silent_mins)
                c1_prob = max(c1_prob, 0.78 if s_mins == 1 else min(0.98, 0.86 + 0.03 * s_mins))
            c2_prob = _sigmoid_calibrate(float(ch2_raw[idx]), self.ch2_median, self.ch2_threshold)
            c3_prob = _sigmoid_calibrate(float(ch3_raw.iloc[idx]), self.ch3_median, self.ch3_threshold)
            fused = round(1.0 - (1.0 - c1_prob) * (1.0 - c2_prob) * (1.0 - c3_prob), 4)

            pv, pl, pm = past_ref.get((svc, w_idx), (0.0, None, None))
            benign_suppressed = self._is_benign_burst(row, pv, pl, pm)

            base_trig = base_trigger_map.get((w_idx, svc), False)
            err_rate = float(row.error_rate)
            lat = _opt_float(getattr(row, "p95_latency_ms", None))
            cpu = _opt_float(getattr(row, "cpu_mean_pct", None))
            mem = _opt_float(getattr(row, "mem_mean_pct", None))
            reason_str = str(ch1_reasons.iloc[idx])

            if benign_suppressed:
                fused = min(fused, 0.20)
                is_anom = False
                early_warn = False
                category: AnomalyCategory = "BENIGN_SPIKE_SUPPRESSED"
                summary = (
                    f"Benign traffic burst suppressed on {svc} "
                    f"(volume={int(row.log_volume)}, err_rate={err_rate:.2%}, unseen_tpl=0)"
                )
            else:
                is_anom = fused >= self.fused_threshold
                early_warn = (not is_anom) and (fused >= 0.35)
                if not is_anom and not early_warn:
                    category = "NORMAL"
                    summary = f"{svc} nominal (score={fused:.2f})"
                else:
                    if bool(row.heartbeat_missing) and int(row.consecutive_silent_mins) >= 1 and "heartbeat_silence" in reason_str:
                        category = "HEARTBEAT_SILENCE"
                    elif err_rate >= 0.05 or int(row.error_count) >= 3 or "error_rate" in reason_str:
                        category = "ERROR_SPIKE"
                    elif "latency" in reason_str or (lat is not None and pl is not None and lat > max(pl * 2.0, pl + 60.0)):
                        category = "LATENCY_SPIKE"
                    elif c3_prob >= max(c1_prob, c2_prob) and c3_prob >= 0.45:
                        category = "SEQUENCE_ANOMALY"
                    else:
                        category = "METRIC_DRIFT"

                    prefix = "Anomaly" if is_anom else "Early warning"
                    detail = reason_str if reason_str else f"ch1={c1_prob:.2f}, ch2={c2_prob:.2f}, ch3={c3_prob:.2f}"
                    summary = f"{prefix} ({category}) on {svc}: {detail}"

            findings.append(
                AnomalyFinding(
                    window_index=w_idx,
                    service=svc,
                    anomaly_score=fused,
                    channel_scores={
                        "ch1_metric_silence": c1_prob,
                        "ch2_iforest": c2_prob,
                        "ch3_markov_sequence": c3_prob,
                    },
                    baseline_triggered=base_trig,
                    is_anomalous=is_anom,
                    category=category,
                    early_warning=early_warn,
                    summary=summary,
                    evidence_log_ids=_parse_sample_ids(getattr(row, "sample_log_ids", "[]")),
                    metric_evidence={
                        "error_rate": err_rate,
                        "p95_latency_ms": lat,
                        "cpu_mean_pct": cpu,
                        "mem_mean_pct": mem,
                        "log_volume": float(row.log_volume),
                        "consecutive_silent_mins": float(row.consecutive_silent_mins),
                    },
                )
            )

        findings.sort(key=lambda f: (f.window_index, f.service))
        return findings

    def score_windows_frame(
        self,
        windows_df: pd.DataFrame,
        sessions_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Vectorized fast scorer returning a DataFrame (ideal for 100k+ row batch training/evaluation)."""
        if windows_df.empty:
            return pd.DataFrame(
                columns=[
                    "window_index",
                    "service",
                    "anomaly_score",
                    "ch1_metric_score",
                    "ch2_iforest_score",
                    "ch3_sequence_score",
                    "is_anomalous",
                    "early_warning",
                ]
            )
        if not self.is_fitted:
            min_w = int(windows_df["window_index"].min())
            max_w = int(windows_df["window_index"].max())
            warmup_end = min_w + max(6, int((max_w - min_w + 1) * 0.3))
            warmup = windows_df[windows_df["window_index"] <= warmup_end]
            self.fit(warmup if len(warmup) >= 10 else windows_df, clean_sessions_df=sessions_df)

        ch1_raw, _, active_silence = self._compute_ch1_raw_series(windows_df)
        ch2_raw = self._score_iforest_raw(windows_df)
        ch3_raw, _ = self._compute_ch3_window_raw(windows_df, sessions_df)

        def _vec_sigmoid(raw_arr: np.ndarray, med_val: float, thr_val: float) -> np.ndarray:
            denom = max(thr_val - med_val, 1e-3)
            norm = (raw_arr - med_val) / denom
            logit = np.clip(3.2 * (norm - 0.92), -20.0, 20.0)
            probs = 1.0 / (1.0 + np.exp(-logit))
            probs = np.where((np.isnan(raw_arr)) | (raw_arr <= 0.0), 0.0, np.clip(probs, 0.0, 0.995))
            return np.round(probs, 4)

        c1 = _vec_sigmoid(ch1_raw.to_numpy(dtype=float), self.ch1_median, self.ch1_threshold)
        sil_mask = active_silence.to_numpy(dtype=bool)
        if np.any(sil_mask):
            s_mins = windows_df["consecutive_silent_mins"].astype(int).to_numpy()
            sil_floor = np.where(s_mins == 1, 0.78, np.minimum(0.98, 0.86 + 0.03 * s_mins))
            c1 = np.where(sil_mask, np.maximum(c1, sil_floor), c1)

        c2 = _vec_sigmoid(np.asarray(ch2_raw, dtype=float), self.ch2_median, self.ch2_threshold)
        c3 = _vec_sigmoid(ch3_raw.to_numpy(dtype=float), self.ch3_median, self.ch3_threshold)
        fused = np.round(1.0 - (1.0 - c1) * (1.0 - c2) * (1.0 - c3), 4)
        is_anom = (fused >= self.fused_threshold).astype(int)
        early_warn = ((is_anom == 0) & (fused >= 0.35)).astype(int)

        return pd.DataFrame(
            {
                "window_index": windows_df["window_index"].astype(int).to_numpy(),
                "service": windows_df["service"].astype(str).to_numpy(),
                "anomaly_score": fused,
                "ch1_metric_score": c1,
                "ch2_iforest_score": c2,
                "ch3_sequence_score": c3,
                "is_anomalous": is_anom,
                "early_warning": early_warn,
            }
        ).sort_values(["window_index", "service"]).reset_index(drop=True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "AnomalyAgent":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected AnomalyAgent in {path}, got {type(obj)}")
        return obj
