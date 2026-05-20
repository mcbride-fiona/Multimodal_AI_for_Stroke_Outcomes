"""
Ordinal regression losses for mRS prediction.

Includes:
- SoftOrdinalCrossEntropyLoss: Gaussian soft labels for ordinal outcomes
- CORALLoss: Consistent Rank Logits loss
- Evaluation metrics: EMD, expected value error, calibration
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import stats


# =============================================================================
# SIGMA CALCULATION HELPERS
# =============================================================================

def sigma_from_coverage(coverage=0.80, within_k=1):
    """
    Calculate Gaussian σ to achieve desired coverage within ±k of true label.

    For 80% within ±1: σ ≈ 0.78
    For 95% within ±1: σ ≈ 0.51
    For 68% within ±1: σ ≈ 1.0 (by definition of σ)

    Args:
        coverage: Desired probability mass within ±k (e.g., 0.80)
        within_k: Distance from true label (default 1)

    Returns:
        σ value for Gaussian soft labels

    Example:
        >>> sigma_from_coverage(0.80, 1)  # 80% within ±1
        0.7803
    """
    z = stats.norm.ppf((1 + coverage) / 2)
    sigma = within_k / z
    return sigma


# Pre-computed common values
SIGMA_80_WITHIN_1 = sigma_from_coverage(0.80, 1)  # ≈ 0.78
SIGMA_90_WITHIN_1 = sigma_from_coverage(0.90, 1)  # ≈ 0.61
SIGMA_95_WITHIN_1 = sigma_from_coverage(0.95, 1)  # ≈ 0.51


# =============================================================================
# SOFT LABEL GENERATION
# =============================================================================

def create_gaussian_soft_labels(labels, num_classes, sigma):
    """
    Create Gaussian soft label distributions from hard labels.

    Args:
        labels: [B] - hard ordinal labels (0 to num_classes-1)
        num_classes: Total number of classes (e.g., 7 for mRS 0-6)
        sigma: Gaussian standard deviation

    Returns:
        soft_labels: [B, num_classes] - probability distributions
    """
    device = labels.device
    class_indices = torch.arange(num_classes, device=device).float()
    labels_expanded = labels.unsqueeze(1).float()

    # Gaussian: exp(-0.5 * ((class - true_class) / sigma)^2)
    distances_sq = (class_indices - labels_expanded) ** 2
    soft_labels = torch.exp(-0.5 * distances_sq / (sigma ** 2))

    # Normalize to sum to 1
    soft_labels = soft_labels / soft_labels.sum(dim=1, keepdim=True)

    return soft_labels


# =============================================================================
# EVALUATION METRICS FOR ORDINAL DISTRIBUTIONS
# =============================================================================

def earth_movers_distance(pred_probs, true_labels, num_classes=None):
    """
    Compute Earth Mover's Distance (Wasserstein-1) between predicted
    distribution and true label.

    EMD measures the "work" needed to transform one distribution into another,
    where work = amount * distance moved. This is ideal for ordinal outcomes
    because predicting 3 when true is 4 costs less than predicting 0.

    Args:
        pred_probs: [B, K] - predicted probability distributions
        true_labels: [B] - true ordinal labels

    Returns:
        emd: [B] - EMD for each sample
    """
    if num_classes is None:
        num_classes = pred_probs.size(1)

    device = pred_probs.device
    batch_size = pred_probs.size(0)

    # Create one-hot encoding for true labels
    true_dist = torch.zeros(batch_size, num_classes, device=device)
    true_dist.scatter_(1, true_labels.unsqueeze(1), 1.0)

    # EMD = sum of absolute cumulative differences
    # This is equivalent to Wasserstein-1 for 1D distributions
    pred_cumsum = torch.cumsum(pred_probs, dim=1)
    true_cumsum = torch.cumsum(true_dist, dim=1)

    emd = torch.abs(pred_cumsum - true_cumsum).sum(dim=1)

    return emd


def expected_value_error(pred_probs, true_labels):
    """
    Compute error between expected value of predicted distribution and true label.

    E[pred] = sum_k k * P(k)
    Error = |E[pred] - true_label|

    Args:
        pred_probs: [B, K] - predicted probability distributions
        true_labels: [B] - true ordinal labels

    Returns:
        error: [B] - absolute error for each sample
    """
    num_classes = pred_probs.size(1)
    device = pred_probs.device

    class_values = torch.arange(num_classes, dtype=pred_probs.dtype, device=device)
    expected = (pred_probs * class_values).sum(dim=1)

    error = torch.abs(expected - true_labels.float())
    return error


def kl_divergence_ordinal(pred_probs, true_labels, sigma):
    """
    Compute KL divergence between predicted distribution and Gaussian soft target.

    Args:
        pred_probs: [B, K] - predicted probability distributions
        true_labels: [B] - true ordinal labels
        sigma: Gaussian σ for soft targets

    Returns:
        kl_div: [B] - KL divergence for each sample
    """
    num_classes = pred_probs.size(1)

    # Create soft target distribution
    soft_targets = create_gaussian_soft_labels(true_labels, num_classes, sigma)

    # KL(soft_target || pred) = sum_k soft_target[k] * log(soft_target[k] / pred[k])
    # Clamp to avoid log(0)
    pred_probs_clamped = torch.clamp(pred_probs, min=1e-8)
    soft_targets_clamped = torch.clamp(soft_targets, min=1e-8)

    kl_div = (soft_targets_clamped * (soft_targets_clamped.log() - pred_probs_clamped.log())).sum(dim=1)

    return kl_div


def compute_ordinal_metrics(pred_probs, true_labels, sigma=SIGMA_80_WITHIN_1):
    """
    Compute all ordinal evaluation metrics.

    Args:
        pred_probs: [B, K] - predicted probability distributions (softmax output)
        true_labels: [B] - true ordinal labels
        sigma: Gaussian σ for KL divergence calculation

    Returns:
        dict with:
            - emd_mean: Mean Earth Mover's Distance
            - emd_std: Std of EMD
            - expected_error_mean: Mean expected value error
            - expected_error_std: Std of expected value error
            - kl_div_mean: Mean KL divergence
            - accuracy: Standard accuracy (argmax)
            - within_1_accuracy: Accuracy within ±1 of true label
    """
    # EMD
    emd = earth_movers_distance(pred_probs, true_labels)

    # Expected value error
    ev_error = expected_value_error(pred_probs, true_labels)

    # KL divergence
    kl_div = kl_divergence_ordinal(pred_probs, true_labels, sigma)

    # Standard accuracy
    pred_classes = pred_probs.argmax(dim=1)
    accuracy = (pred_classes == true_labels).float().mean()

    # Within-1 accuracy
    within_1 = (torch.abs(pred_classes - true_labels) <= 1).float().mean()

    # MAE (hard prediction)
    mae = torch.abs(pred_classes.float() - true_labels.float()).mean()

    return {
        'emd_mean': emd.mean().item(),
        'emd_std': emd.std().item(),
        'expected_error_mean': ev_error.mean().item(),
        'expected_error_std': ev_error.std().item(),
        'kl_div_mean': kl_div.mean().item(),
        'accuracy': accuracy.item(),
        'within_1_accuracy': within_1.item(),
        'mae': mae.item(),
    }


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

class CORALLoss(nn.Module):
    """
    CORAL: Consistent Rank Logits loss for ordinal regression.
    
    Paper: https://arxiv.org/abs/1901.07884
    
    For K classes (e.g., mRS 0-6, K=7), predicts K-1 binary thresholds:
    - Threshold 0: P(y > 0)
    - Threshold 1: P(y > 1)
    - ...
    - Threshold K-2: P(y > K-2)
    
    This naturally encodes ordinality: if y > 3, then y > 2, y > 1, y > 0.
    """
    
    def __init__(self, num_classes=7, class_weights=None, reduction='mean'):
        """
        Args:
            num_classes: Number of ordinal classes (e.g., 7 for mRS 0-6)
            class_weights: Optional class weights [num_classes] for imbalanced data
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.num_classes = num_classes
        self.num_thresholds = num_classes - 1  # K-1 thresholds
        self.reduction = reduction
        
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None
    
    def forward(self, logits, labels):
        """
        Args:
            logits: [B, K-1] - threshold logits (NOT K classes!)
            labels: [B] - ordinal labels (0 to K-1)
        
        Returns:
            loss: scalar (if reduction='mean') or [B] (if reduction='none')
        """
        batch_size = labels.size(0)
        
        # Validate shapes
        assert logits.size(1) == self.num_thresholds, \
            f"Expected {self.num_thresholds} threshold logits, got {logits.size(1)}"
        
        # Create ordinal targets: [B, K-1]
        # For label=2: targets = [1, 1, 0, 0, 0, 0] (>0: yes, >1: yes, >2: no, ...)
        levels = torch.arange(self.num_thresholds, device=logits.device).unsqueeze(0)
        labels_expanded = labels.unsqueeze(1)
        ordinal_targets = (labels_expanded > levels).float()
        
        # Binary cross-entropy for each threshold
        # logits are raw (not sigmoid), so use binary_cross_entropy_with_logits
        loss = F.binary_cross_entropy_with_logits(
            logits, 
            ordinal_targets, 
            reduction='none'
        )
        
        # Apply class weights if provided
        if self.class_weights is not None:
            # Expand weights: [B, K-1]
            weights = self.class_weights[labels].unsqueeze(1)
            loss = loss * weights
        
        # Reduce
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss.mean(dim=1)  # Average over thresholds, keep batch dim


def coral_logits_to_class_probs(logits):
    """
    Convert CORAL threshold logits to class probabilities.
    
    Args:
        logits: [B, K-1] - threshold logits
    
    Returns:
        probs: [B, K] - class probabilities (sum to 1)
    """
    # Convert logits to cumulative probabilities
    # P(y > k) = sigmoid(logit_k)
    sigmoid_logits = torch.sigmoid(logits)  # [B, K-1]
    
    # Pad to get P(y > -1) = 1 and P(y > K-1) = 0
    # cumprobs[k] = P(y > k-1) for k=0,1,...,K-1
    ones = torch.ones(sigmoid_logits.size(0), 1, device=logits.device)
    zeros = torch.zeros(sigmoid_logits.size(0), 1, device=logits.device)
    
    cumprobs_greater = torch.cat([ones, sigmoid_logits, zeros], dim=1)
    
    # P(y = k) = P(y > k-1) - P(y > k)
    probs = cumprobs_greater[:, :-1] - cumprobs_greater[:, 1:]
    
    # Ensure probabilities are non-negative (numerical stability)
    probs = torch.clamp(probs, min=1e-7)
    
    # Normalize to sum to 1
    probs = probs / probs.sum(dim=1, keepdim=True)
    
    return probs


def coral_predict_class(logits):
    """
    Predict class from CORAL threshold logits.
    
    Args:
        logits: [B, K-1] - threshold logits
    
    Returns:
        predictions: [B] - predicted class (0 to K-1)
    """
    probs = coral_logits_to_class_probs(logits)
    return torch.argmax(probs, dim=1)


def coral_predict_expected_value(logits):
    """
    Predict expected class value from CORAL threshold logits.
    More robust than argmax for ordinal outcomes.
    
    Args:
        logits: [B, K-1] - threshold logits
    
    Returns:
        expected_values: [B] - expected class values (continuous)
    """
    probs = coral_logits_to_class_probs(logits)
    num_classes = probs.size(1)
    
    # E[y] = sum_k k * P(y=k)
    class_values = torch.arange(num_classes, dtype=probs.dtype, device=probs.device)
    expected = (probs * class_values).sum(dim=1)
    
    return expected

class SoftOrdinalCrossEntropyLoss(nn.Module):
    """
    Cross-entropy with Gaussian soft labels that encode ordinal distance.

    Instead of hard label [0,0,1,0,0,0,0] for class 2,
    use soft label like [0.02, 0.14, 0.68, 0.14, 0.02, 0, 0]

    This penalizes distant predictions more than close ones.

    Sigma controls the spread of the Gaussian:
    - sigma=0.78: 80% of mass within ±1 of true label (RECOMMENDED)
    - sigma=0.61: 90% of mass within ±1 of true label
    - sigma=1.0:  68% of mass within ±1 of true label

    Use sigma_from_coverage(0.80, 1) to compute sigma for 80% within ±1.

    Example soft labels for true_label=3, sigma=0.78:
        mRS:  0      1      2      3      4      5      6
        prob: 0.001  0.027  0.233  0.478  0.233  0.027  0.001
    """

    def __init__(self, num_classes=7, sigma=None, coverage=0.80, class_weights=None):
        """
        Args:
            num_classes: Number of ordinal classes (7 for mRS 0-6)
            sigma: Gaussian σ (if None, computed from coverage)
            coverage: Desired mass within ±1 if sigma not provided (default 0.80)
            class_weights: Optional class weights for imbalanced data
        """
        super().__init__()
        self.num_classes = num_classes

        # Compute sigma from coverage if not provided
        if sigma is None:
            self.sigma = sigma_from_coverage(coverage, within_k=1)
        else:
            self.sigma = sigma

        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None

    def forward(self, logits, labels):
        """
        Args:
            logits: [B, num_classes] - raw logits (not softmaxed)
            labels: [B] - hard ordinal labels (0 to num_classes-1)

        Returns:
            loss: scalar - mean loss over batch
        """
        # Create soft targets using helper function
        soft_labels = create_gaussian_soft_labels(labels, self.num_classes, self.sigma)

        # Cross-entropy with soft labels (KL divergence equivalent)
        log_probs = F.log_softmax(logits, dim=1)
        loss = -(soft_labels * log_probs).sum(dim=1)

        # Apply class weights if provided
        if self.class_weights is not None:
            weights = self.class_weights[labels]
            loss = loss * weights

        return loss.mean()

    def get_soft_labels(self, labels):
        """Get the soft label distribution for visualization/debugging."""
        return create_gaussian_soft_labels(labels, self.num_classes, self.sigma)


class EMDLoss(nn.Module):
    """
    Earth Mover's Distance (Wasserstein-1) loss for ordinal outcomes.

    Directly minimizes the EMD between predicted distribution and true label.
    This naturally encodes ordinal structure: predicting 3 when true is 4
    incurs less loss than predicting 0.

    Note: This operates on softmax probabilities, not logits.
    """

    def __init__(self, num_classes=7, class_weights=None):
        super().__init__()
        self.num_classes = num_classes

        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None

    def forward(self, logits, labels):
        """
        Args:
            logits: [B, num_classes] - raw logits
            labels: [B] - hard ordinal labels

        Returns:
            loss: scalar - mean EMD over batch
        """
        # Convert to probabilities
        probs = F.softmax(logits, dim=1)

        # Compute EMD
        emd = earth_movers_distance(probs, labels, self.num_classes)

        # Apply class weights if provided
        if self.class_weights is not None:
            weights = self.class_weights[labels]
            emd = emd * weights

        return emd.mean()


class CombinedOrdinalLoss(nn.Module):
    """
    Combination of soft cross-entropy and EMD loss.

    loss = alpha * SoftCE + (1 - alpha) * EMD

    This balances learning good probability distributions (CE)
    with minimizing ordinal distance (EMD).
    """

    def __init__(self, num_classes=7, sigma=None, coverage=0.80,
                 alpha=0.5, class_weights=None):
        """
        Args:
            num_classes: Number of ordinal classes
            sigma: Gaussian σ for soft labels
            coverage: Coverage for sigma if not provided
            alpha: Weight for soft CE (1-alpha for EMD)
            class_weights: Optional class weights
        """
        super().__init__()
        self.alpha = alpha
        self.soft_ce = SoftOrdinalCrossEntropyLoss(
            num_classes=num_classes,
            sigma=sigma,
            coverage=coverage,
            class_weights=class_weights
        )
        self.emd = EMDLoss(num_classes=num_classes, class_weights=class_weights)

    def forward(self, logits, labels):
        ce_loss = self.soft_ce(logits, labels)
        emd_loss = self.emd(logits, labels)
        return self.alpha * ce_loss + (1 - self.alpha) * emd_loss