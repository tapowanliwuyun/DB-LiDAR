import torch


def fscore(dist1, dist2, threshold=0.05):
    """Compute F-score from squared distances and a radius in metres."""
    radius_squared = threshold ** 2
    precision = (dist1 <= radius_squared).float().mean(dim=1)
    recall = (dist2 <= radius_squared).float().mean(dim=1)
    total = precision + recall
    score = torch.where(total > 0, 2 * precision * recall / total, torch.zeros_like(total))
    return score, precision, recall
