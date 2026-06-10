import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    logits = logits / max(float(temperature), 1e-6)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def multiclass_log_loss(labels: np.ndarray, probs: np.ndarray) -> float:
    return float(log_loss(labels, probs, labels=[0, 1, 2]))


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 80) -> float:
    """Fit scalar temperature on validation logits by minimizing NLL."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)
    temperature = torch.ones(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([temperature], lr=0.05, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits_t / temperature.clamp_min(1e-4), labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature.detach().clamp(0.5, 5.0).item())
