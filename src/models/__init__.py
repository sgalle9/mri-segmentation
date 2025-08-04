from .unet import UNet


def get_model(name: str, params: dict):
    if name == "UNet":
        return UNet(**params)
    else:
        raise ValueError(f"Model '{name}' not recognized.")
