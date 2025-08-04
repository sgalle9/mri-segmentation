from pathlib import Path

import nibabel as nib
import torch
import yaml
from einops import rearrange
from pytorch_lightning import seed_everything
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2.functional import resize
from tqdm import tqdm

from src.dataset import TestDataset, test_collate_fn
from src.models import get_model
from src.transforms import get_transforms
from src.utils.config_utils import handle_reproducibility, load_config


def run_inference(model, dataloader, output_dir: Path):
    """Runs inference and saves predictions."""
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    model.to(device)
    model.eval()

    with torch.no_grad():
        for filenames, affines, images in tqdm(dataloader, desc="Running Inference"):
            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1).detach().cpu()

            # Post-processing
            predictions = resize(predictions, size=(240, 240), interpolation=InterpolationMode.NEAREST)
            predictions = rearrange(predictions, "(batch slice) H W -> batch H W slice", batch=len(filenames))
            predictions = predictions.numpy().astype("uint8")

            # Save predictions
            for filename, affine, pred in zip(filenames, affines, predictions):
                obs_name = Path(filename).stem
                obs_output_dir = output_dir / obs_name
                obs_output_dir.mkdir(parents=True, exist_ok=True)

                pred = nib.Nifti1Image(pred, affine)
                nib.save(pred, obs_output_dir / f"{obs_name}_seg.nii")


def test():
    test_config = load_config()

    # Load the configuration from the training run that produced the loaded checkpoint.
    with open(test_config["train_config_path"], "r", encoding="utf-8") as f:
        train_config = yaml.safe_load(f)

    # rs_numpy, rs_torch = handle_reproducibility(train_config["seed"])
    seed_everything(train_config["seed"], workers=True)

    # NOTE: "You are using a CUDA device ('NVIDIA GeForce RTX 3090') that has Tensor Cores. To properly utilize them, you should set `torch.set_float32_matmul_precision('medium' | 'high')` which will trade-off precision for performance." For more details, read https://pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
    # torch.set_float32_matmul_precision('high')
    # NOTE: "Only" use when input sizes are constant. Check https://discuss.pytorch.org/t/what-does-torch-backends-cudnn-benchmark-do/5936
    # Dropping the last batch might not be necessary: https://discuss.pytorch.org/t/if-i-set-torch-backends-cudnn-benchmark-true-should-i-also-set-drop-last-in-dataloader/137860
    torch.backends.cudnn.benchmark = True

    # ==================================================
    # Data Preparation
    # ==================================================
    # Use test-specific transforms if provided; otherwise, fall back to the training config.
    transforms_config = test_config.get("test_transforms", train_config["val_transforms"])
    transforms = get_transforms(transforms_config)

    test_dataset = TestDataset(path=test_config["input_dir"], transforms=transforms)

    test_loader = torch.utils.data.DataLoader(
        test_dataset, shuffle=False, collate_fn=test_collate_fn, **test_config["test_loader"]
    )

    # ==================================================
    # Model initialization
    # ==================================================
    # Initialize the model using the training config.
    model = get_model(**train_config["model"])

    model_weights = torch.load(test_config["model_checkpoint"], map_location="cpu")["state_dict"]
    # Remove 'model.' prefix from keys, which is added by PyTorch Lightning.
    model_weights = {name[6:]: param for name, param in model_weights.items() if name.startswith("model")}
    model.load_state_dict(model_weights)

    # When the number of observations is small, compiling the model might not be worth it.
    model = torch.compile(model, **test_config["compile"])

    # ==================================================
    # Testing Process
    # ==================================================
    output_dir = Path(test_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    run_inference(model=model, dataloader=test_loader, output_dir=output_dir)


if __name__ == "__main__":
    test()
