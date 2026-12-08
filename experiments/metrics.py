"""Binary metrics with bonafide=0, spoof=1 and higher scores meaning bonafide.

The t-DCF formula follows the ASVspoof 2019 legacy cost model:
https://github.com/asvspoof-challenge/2021/blob/main/eval-package/archived-package-stage-1/LA/package-stage-1/eval_metrics.py
Tied scores move together so that every operating point is attainable.
"""

from dataclasses import dataclass

import numpy as np


def validate_scores(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Labels and finite scores must be matching one-dimensional arrays.")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Metrics require both bonafide=0 and spoof=1 trials.")
    return labels, scores


def det_curve(labels, scores):
    """Return FRR, FAR and thresholds; accept bonafide when score > threshold."""
    labels, scores = validate_scores(labels, scores)
    order = np.argsort(scores, kind="stable")
    sorted_scores, genuine = scores[order], labels[order] == 0
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    rejected_genuine = np.cumsum(genuine)[ends]
    rejected_spoof = ends + 1 - rejected_genuine
    frr = np.r_[0.0, rejected_genuine / genuine.sum()]
    far = np.r_[1.0, 1 - rejected_spoof / (~genuine).sum()]
    thresholds = np.r_[np.nextafter(sorted_scores[0], -np.inf), sorted_scores[ends]]
    return frr, far, thresholds


def eer(labels, scores):
    """Return interpolated EER fraction and an empirical nearest-EER threshold."""
    frr, far, thresholds = det_curve(labels, scores)
    diff = frr - far
    upper = np.flatnonzero(diff >= 0)[0]
    if upper == 0 or diff[upper] == 0:
        value = frr[upper]
    else:
        lower = upper - 1
        weight = -diff[lower] / (diff[upper] - diff[lower])
        value = frr[lower] + weight * (frr[upper] - frr[lower])
    return float(value), float(thresholds[np.argmin(np.abs(diff))])


def auc_roc(labels, scores):
    """Compute trapezoidal ROC area, assigning half credit to tied trials."""
    frr, far, _ = det_curve(labels, scores)
    # FAR decreases along DET points; integrate in increasing FAR order.
    return float(np.sum(np.diff(far[::-1]) * (2 - frr[::-1][1:] - frr[::-1][:-1]) / 2))


@dataclass(frozen=True)
class ASVErrorRates:
    """Reference ASV errors at its fixed operating point, all in fractions."""

    pfa: float
    pmiss: float
    pmiss_spoof: float

    def __post_init__(self):
        if any(not np.isfinite(x) or not 0 <= x <= 1 for x in (
            self.pfa, self.pmiss, self.pmiss_spoof
        )):
            raise ValueError("ASV error rates must be finite fractions in [0, 1].")


def min_tdcf(labels, scores, asv: ASVErrorRates):
    """ASVspoof 2019 normalized legacy min t-DCF with official default costs.

    Ptar=.9405, Pnon=.0095, Pspoof=.05; Cmiss_asv=Cmiss_cm=1,
    Cfa_asv=Cfa_cm=10. ASV rates must come from reference ASV scores.
    """
    c1 = 0.9405 * (1 - asv.pmiss) - 0.0095 * 10 * asv.pfa
    c2 = 10 * 0.05 * (1 - asv.pmiss_spoof)
    if min(c1, c2) <= 0:
        raise ValueError("ASV rates yield nonpositive t-DCF weights or normalization.")
    frr, far, _ = det_curve(labels, scores)
    return float(np.min((c1 * frr + c2 * far) / min(c1, c2)))


def summarize(labels, scores, asv: ASVErrorRates | None = None):
    """Diagnostic thresholds are estimated on this split, never deployment calibration."""
    frr, far, thresholds = det_curve(labels, scores)
    eer_value, eer_threshold = eer(labels, scores)
    best = np.argmin((frr + far) / 2)
    return {
        "eer_pct": eer_value * 100,
        "eer_threshold": eer_threshold,
        "auc_roc": auc_roc(labels, scores),
        "best_threshold": float(thresholds[best]),
        "balanced_error_pct": float((frr[best] + far[best]) * 50),
        "min_tdcf": min_tdcf(labels, scores, asv) if asv else None,
        "tdcf_status": "computed_2019_legacy" if asv else "reference_asv_rates_required",
    }
