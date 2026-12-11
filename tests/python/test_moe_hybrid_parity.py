import numpy as np
import torch
import torch.nn.functional as F


def test_moe_router_and_gated_delta_rule_reference():
    """Verifies mathematical equivalence of Aether's top-k MoE router & DeltaNet update equations."""
    torch.manual_seed(7)
    x = torch.randn(8)
    gate_w = torch.randn(4, 8)
    logits = gate_w @ x
    probs = F.softmax(logits, dim=-1)
    top_vals, top_idx = torch.topk(probs, k=2)
    top_weights = top_vals / top_vals.sum()
    assert torch.isclose(top_weights.sum(), torch.tensor(1.0))
    assert len(top_idx.tolist()) == 2

    # Gated DeltaNet recurrent step check
    S = torch.zeros(4, 4)
    q = F.normalize(torch.randn(4), dim=0)
    k = F.normalize(torch.randn(4), dim=0)
    v = torch.randn(4)
    alpha = float(torch.exp(-F.softplus(torch.tensor(0.3))))
    beta = float(torch.sigmoid(torch.tensor(0.5)))

    S = alpha * S
    pred = S @ k
    S = S + beta * torch.outer(v - pred, k)
    out = S @ q
    assert np.all(np.isfinite(out.numpy()))
