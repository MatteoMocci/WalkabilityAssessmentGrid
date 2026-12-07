"""CrowdLayer (Rodrigues & Pereira 2018, AAAI), VW+B variant, for learning from individual raters.

The base model predicts the latent class distribution p = softmax(z). Rater r sees
    a_r = w_r * p + b_r          (elementwise; w_r starts at 1, b_r at 0)
and a_r is treated as logits of that rater's label: loss = CE(a_r, rating_r).
As in the paper, the layer acts on the softmax probabilities, not on the logits.
At test time the crowd layer is dropped and p is the prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrowdLayerVWB(nn.Module):
    """Per-rater vector of weights and biases over the classes (VW+B): 2 * n_classes parameters per rater."""

    def __init__(self, n_raters: int, n_classes: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_raters, n_classes))
        self.bias = nn.Parameter(torch.zeros(n_raters, n_classes))

    def forward(self, probs: torch.Tensor, raters: torch.Tensor) -> torch.Tensor:
        """probs [B, C], raters [B, R] rater indices -> crowd logits [B, R, C]."""
        return probs.unsqueeze(1) * self.weight[raters] + self.bias[raters]


class CrowdLoss(nn.Module):
    """
    Mean CE over every (point, rater) label, through that rater's crowd layer.
    target: [B, R, 2] with (rater index, class 0..C-1); with R = 2 raters per point this is the
    mean of the two raters' losses, the same weighting as the soft-label CE baseline.
    """

    def __init__(self, crowd: CrowdLayerVWB):
        super().__init__()
        self.crowd = crowd

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        crowd_logits = self.crowd(F.softmax(logits, dim=1), target[..., 0])
        return F.cross_entropy(crowd_logits.flatten(0, 1), target[..., 1].flatten())
