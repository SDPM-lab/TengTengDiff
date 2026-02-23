"""
PRO (Per-Region Overlap) evaluation metric for anomaly localization.
Based on MVTec 3D-AD evaluation framework.
Reference: https://github.com/yinyjin/DualAnoDiff
"""

import numpy as np
from bisect import bisect
from scipy.ndimage import label


class GroundTruthComponent:
    """Manages anomaly scores within individual ground truth regions."""

    def __init__(self, positives):
        self.positives = positives
        self.scores = []

    def add_score(self, score):
        """Add anomaly score to this component."""
        self.scores.append(score)

    def get_overlap(self, threshold):
        """Calculate overlap ratio at given threshold."""
        if len(self.scores) == 0:
            return 0.0
        self.scores.sort()
        pos = bisect(self.scores, threshold)
        return 1.0 - (float(pos) / len(self.scores))


def trapezoid(x, y, x_max=None):
    """
    Calculate area under curve using trapezoidal rule.

    Args:
        x: x-coordinates
        y: y-coordinates
        x_max: optional upper bound for integration

    Returns:
        Area under curve
    """
    x = np.array(x)
    y = np.array(y)

    if x_max is not None:
        # Interpolate at x_max if needed
        if x[-1] > x_max:
            idx = np.searchsorted(x, x_max)
            if idx > 0 and x[idx] != x_max:
                # Linear interpolation
                y_max = y[idx-1] + (y[idx] - y[idx-1]) * (x_max - x[idx-1]) / (x[idx] - x[idx-1])
                x = np.append(x[:idx], x_max)
                y = np.append(y[:idx], y_max)

    # Trapezoidal rule
    area = np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2)
    return area


def collect_anomaly_scores(ground_truth, anomaly_map):
    """
    Collect anomaly scores from connected components in ground truth.

    Args:
        ground_truth: Binary ground truth mask (H, W), 1=anomaly, 0=normal
        anomaly_map: Anomaly score map (H, W), higher=more anomalous

    Returns:
        components: List of GroundTruthComponent objects
        fp_scores: List of false positive pixel scores
    """
    # Label connected components in ground truth
    labeled_gt, num_components = label(ground_truth)

    components = []
    fp_scores = []

    for i in range(1, num_components + 1):
        component_mask = labeled_gt == i
        component = GroundTruthComponent(np.sum(component_mask))

        # Collect scores for this component
        scores = anomaly_map[component_mask]
        for score in scores:
            component.add_score(score)

        components.append(component)

    # Collect false positive scores (predicted anomaly but actually normal)
    normal_mask = ground_truth == 0
    fp_scores = anomaly_map[normal_mask].flatten().tolist()

    return components, fp_scores


def compute_pro(ground_truths, anomaly_maps, num_thresholds=200):
    """
    Compute PRO curve values at equidistant threshold points.

    Args:
        ground_truths: List of binary ground truth masks
        anomaly_maps: List of anomaly score maps
        num_thresholds: Number of threshold points

    Returns:
        fprs: False positive rates
        pros: Per-region overlap values
    """
    # Collect all components and FP scores
    all_components = []
    all_fp_scores = []

    for gt, am in zip(ground_truths, anomaly_maps):
        components, fp_scores = collect_anomaly_scores(gt, am)
        all_components.extend(components)
        all_fp_scores.extend(fp_scores)

    if len(all_components) == 0:
        return [0.0], [0.0]

    # Compute threshold range
    all_fp_scores = np.array(all_fp_scores)
    if len(all_fp_scores) == 0:
        return [0.0], [0.0]

    min_score = min(all_fp_scores.min() if len(all_fp_scores) > 0 else 0,
                    min([min(c.scores) if len(c.scores) > 0 else float('inf') for c in all_components]))
    max_score = max(all_fp_scores.max() if len(all_fp_scores) > 0 else 0,
                    max([max(c.scores) if len(c.scores) > 0 else float('-inf') for c in all_components]))

    thresholds = np.linspace(min_score, max_score, num_thresholds)

    fprs = []
    pros = []

    total_fp_pixels = len(all_fp_scores)

    for threshold in thresholds:
        # Calculate FPR
        if total_fp_pixels > 0:
            fp_count = np.sum(all_fp_scores > threshold)
            fpr = fp_count / total_fp_pixels
        else:
            fpr = 0.0

        # Calculate PRO (mean overlap across all components)
        overlaps = [c.get_overlap(threshold) for c in all_components]
        pro = np.mean(overlaps) if len(overlaps) > 0 else 0.0

        fprs.append(fpr)
        pros.append(pro)

    return fprs, pros


def calculate_au_pro(ground_truths, anomaly_maps, integration_limit=0.3):
    """
    Calculate the area under the PRO curve.

    Args:
        ground_truths: List of binary ground truth masks
        anomaly_maps: List of anomaly score maps
        integration_limit: Upper FPR limit for integration (default 0.3)

    Returns:
        au_pro: Normalized area under PRO curve
    """
    fprs, pros = compute_pro(ground_truths, anomaly_maps)

    # Sort by FPR
    sorted_indices = np.argsort(fprs)
    fprs = np.array(fprs)[sorted_indices]
    pros = np.array(pros)[sorted_indices]

    # Calculate area under PRO curve up to integration_limit
    au_pro = trapezoid(fprs, pros, x_max=integration_limit)

    # Normalize by integration limit
    au_pro = au_pro / integration_limit

    return au_pro
