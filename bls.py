import dataclasses
from typing import Literal

import torch


@dataclasses.dataclass
class BLSConfig:
    tau: float = 0.05
    lam: float = 0.3
    steps: int = 500
    lr: float = 0.03


def _hard_margin(phi_goal: torch.Tensor, phi_neg: torch.Tensor, z: torch.Tensor) -> float:
    return float((phi_goal @ z).min() - (phi_neg @ z).max())


def bls_optimize(model, phi_goal, phi_neg, phi_fit, z_anchor, cfg: BLSConfig):
    # Normalize scores by the spread of the anchor predictions.
    anchor_predictions = (phi_fit @ z_anchor).detach()
    s = anchor_predictions.std().clamp_min(1e-6)
    z = z_anchor.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=cfg.lr)
    for _ in range(cfg.steps):
        softmin_g = -cfg.tau * torch.logsumexp(-(phi_goal @ z) / (s * cfg.tau), dim=0)
        softmax_n = cfg.tau * torch.logsumexp((phi_neg @ z) / (s * cfg.tau), dim=0)
        fit = (((phi_fit @ z - anchor_predictions) / s) ** 2).mean()
        loss = -(softmin_g - softmax_n) + cfg.lam * fit
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            z.copy_(model.project_z(z))
    z = z.detach()
    diagnostics = {
        "margin_anchor": _hard_margin(phi_goal, phi_neg, z_anchor) / float(s),
        "margin": _hard_margin(phi_goal, phi_neg, z) / float(s),
        "cos_anchor": float(torch.cosine_similarity(z.reshape(1, -1), z_anchor.reshape(1, -1))),
        "fit": float((((phi_fit @ z - anchor_predictions) / s) ** 2).mean()),
    }
    return z, diagnostics


@dataclasses.dataclass(kw_only=True)
class BLSSearchConfig:
    mode: Literal["similarity", "lambda_grid"] = "similarity"
    taus: tuple[float, ...] = (0.01, 0.05, 0.2)
    lams: tuple[float, ...] = (0.0, 0.3, 3.0)
    target_similarities: tuple[float, ...] = (0.85, 0.92, 0.96, 0.99)
    bls_steps: int = BLSConfig.steps
    bls_lr: float = BLSConfig.lr


LAMBDA_GRID = (0.1, 0.3, 0.6, 1.0, 2.0, 3.0, 6.0, 10.0, 20.0, 30.0, 60.0, 100.0, 300.0)


def bls_candidates_by_similarity(model, phi_goal, phi_neg, phi_fit, z_anchor, tau, target_similarities, steps, lr):
    candidates = {}
    for lam in (0.0, *LAMBDA_GRID):
        cfg = BLSConfig(tau=tau, lam=lam, steps=steps, lr=lr)
        candidates[lam] = bls_optimize(model, phi_goal, phi_neg, phi_fit, z_anchor, cfg)

    z, diagnostics = candidates[0.0]
    selected = {"unregularized": (z, {**diagnostics, "lambda": 0.0, "target_similarity": None})}
    for target in target_similarities:
        lam = min(LAMBDA_GRID, key=lambda value: abs(candidates[value][1]["cos_anchor"] - target))
        z, diagnostics = candidates[lam]
        selected[f"similarity_{target}"] = (z, {**diagnostics, "lambda": lam, "target_similarity": target})
    return selected


def bls_candidates(model, phi_goal, phi_neg, phi_fit, z_anchor, args: BLSSearchConfig):
    vectors, diagnostics = {}, {}
    for tau in args.taus:
        if args.mode == "lambda_grid":
            for lam in args.lams:
                name = f"bls_tau_{tau}_lambda_{lam}"
                cfg = BLSConfig(tau=tau, lam=lam, steps=args.bls_steps, lr=args.bls_lr)
                vectors[name], diagnostics[name] = bls_optimize(model, phi_goal, phi_neg, phi_fit, z_anchor, cfg)
        else:
            candidates = bls_candidates_by_similarity(
                model, phi_goal, phi_neg, phi_fit, z_anchor, tau, args.target_similarities, args.bls_steps, args.bls_lr
            )
            for key, (z, info) in candidates.items():
                name = f"bls_tau_{tau}_{key}"
                vectors[name], diagnostics[name] = z, info
    return vectors, diagnostics
