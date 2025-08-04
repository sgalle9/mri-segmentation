import torch
from torch.nn import CrossEntropyLoss
from torchmetrics.segmentation import DiceScore, MeanIoU


def get_loss(name: str, params: dict):
    if name == "CrossEntropyLoss":
        if "weight" in params:
            params["weight"] = torch.tensor(params["weight"], dtype=torch.float)
        return CrossEntropyLoss(**params)

    raise ValueError(f"Loss '{name}' not recognized.")


def get_eval_metric(name: str, params: dict):
    if name == "MeanIoU":
        return MeanIoU(**params)

    if name == "DiceScore":
        return DiceScore(**params)

    raise ValueError(f"Evaluation metric '{name}' not recognized.")
