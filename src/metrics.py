"""Information-theoretic metrics for detection-level ensemble proxies."""
import numpy as np

EPS = 1e-12

def entropy_bits(probabilities):
    """Shannon entropy in bits along the final axis."""
    p = np.asarray(probabilities, dtype=np.float64)
    p = np.clip(p, EPS, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    return -np.sum(p * np.log2(p), axis=-1)

def ensemble_disagreement(member_probabilities):
    """
    Entropy(mean member distribution) - mean(entropy(member distribution)).
    Input shape: (n_members, n_classes_plus_background).
    This is only as probabilistically meaningful as the input distributions.
    """
    p = np.asarray(member_probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] < 1:
        raise ValueError("Expected shape (n_members, n_categories).")
    p = np.clip(p, EPS, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(max(0.0, entropy_bits(p.mean(axis=0)) - entropy_bits(p).mean()))

def predictive_entropy(member_probabilities):
    p = np.asarray(member_probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] < 1:
        raise ValueError("Expected shape (n_members, n_categories).")
    p = np.clip(p, EPS, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(entropy_bits(p.mean(axis=0)))

def confidence_background_proxy(class_id, confidence, num_classes):
    """
    Transparent proxy: confidence assigned to top class, residual mass to background.
    Not a calibrated detector posterior; use logits for a publication-grade posterior.
    """
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    p = np.zeros(num_classes + 1, dtype=np.float64)
    p[int(class_id)] = float(np.clip(confidence, 0.0, 1.0))
    p[-1] = 1.0 - p[int(class_id)]
    return p

def uncertainty_label(entropy, disagreement):
    if disagreement >= 0.25 or entropy >= 1.0:
        return "HIGH"
    if disagreement >= 0.08 or entropy >= 0.5:
        return "MEDIUM"
    return "LOW"
