import torch


def task_features(model, obs: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "psi"):
        return model.psi(obs)
    if hasattr(model, "backward_map"):
        backward = model.backward_map(obs)
        return torch.linalg.pinv(backward.double().T).to(backward)
    return model.features(obs)
