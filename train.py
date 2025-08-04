import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.profilers import AdvancedProfiler, PyTorchProfiler, SimpleProfiler

from src.dataset import Dataset, collate_fn
from src.metrics import get_eval_metric, get_loss
from src.models import get_model
from src.transforms import get_transforms
from src.utils.config_utils import handle_reproducibility, load_config
from src.utils.visualization import plot_predictions


def prepare_params_for_logging(config: dict[str, Any]) -> dict[str, Any]:
    """Extracts key hyperparamters from a config dict and formats them for logging in Tensorboard."""
    hparams = {name: config[name] for name in config["hparams"]}
    hparams["batch_size"] = config["train_loader"]["batch_size"]

    def convert_tuples(obj):
        """Converts tuples to lists. Otherwise, Tensorboard logger will ignore them."""
        if isinstance(obj, dict):
            return {key: convert_tuples(value) for key, value in obj.items()}
        elif isinstance(obj, tuple):
            return [convert_tuples(item) for item in obj]
        elif isinstance(obj, list):
            return [convert_tuples(item) for item in obj]
        else:
            return obj

    return convert_tuples(hparams)


class LitModel(pl.LightningModule):
    def __init__(self, model, loss_fn, eval_fn, optimizer_config, scheduler_config):
        super().__init__()
        self.model = model
        self.loss_fn = loss_fn
        self.eval_fn = eval_fn
        self.optimizer_config = optimizer_config
        self.scheduler_config = scheduler_config
        self.best_score = -1

    def training_step(self, batch: tuple, batch_idx: int):
        x, y = batch
        batch_size = len(y)

        outputs = self.model(x)
        loss = self.loss_fn(outputs, y)

        self.log("train_loss", loss, batch_size=batch_size)
        return loss

    def validation_step(self, batch: tuple, batch_idx: int):
        x, y = batch
        batch_size = len(y)

        outputs = self.model(x)
        loss = self.loss_fn(outputs, y)

        predictions = outputs.argmax(dim=1)

        self.log("val_loss", loss, prog_bar=True, batch_size=batch_size, sync_dist=True)
        self.eval_fn.update(predictions, y)

        if self.global_rank == 0 and self.logger and batch_idx == 0:
            # Log N (evenly spaced) predictions from the first batch.
            num_samples_to_log = 5
            num_available = x.shape[0]
            indices = torch.linspace(0, num_available - 1, steps=min(num_samples_to_log, num_available)).long()
            for obs_idx in indices:
                image, label = x[obs_idx].detach().cpu(), y[obs_idx].detach().cpu()
                prediction = predictions[obs_idx].detach().cpu().squeeze()

                mri_slice_t1ce, mri_slice_flair = image[0], image[1]
                fig = plot_predictions(mri_slice_t1ce, mri_slice_flair, prediction, label)
                self.logger.experiment.add_figure(f"prediction_{obs_idx}", fig, self.current_epoch)
                plt.close(fig)

    def on_validation_epoch_end(self):
        eval_score = self.eval_fn.compute()
        self.log("val_dice", eval_score, prog_bar=True)
        self.eval_fn.reset()

        # metric has to be called 'hp_metric', otherwise it won't appear: https://lightning.ai/docs/pytorch/latest/extensions/logging.html#logging-hyperparameters
        self.best_score = max(eval_score, self.best_score)
        self.log("hp_metric", self.best_score)

    def configure_optimizers(self):
        optimizer = getattr(torch.optim, self.optimizer_config["name"])(
            self.model.parameters(), **self.optimizer_config["params"]
        )
        scheduler = getattr(torch.optim.lr_scheduler, self.scheduler_config["name"])(
            optimizer, **self.scheduler_config["params"]
        )

        lr_scheduler_config = {"scheduler": scheduler, "interval": "epoch", "frequency": 1}
        if self.scheduler_config["name"] == "ReduceLROnPlateau":
            lr_scheduler_config["monitor"] = "val_loss"
            # This ensures the monitored metric ('val_loss') is available when the scheduler steps.
            lr_scheduler_config["frequency"] = self.trainer.check_val_every_n_epoch

        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}


def train():
    config = load_config()

    # rs_numpy, rs_torch = handle_reproducibility(config["seed"])
    pl.seed_everything(config["seed"], workers=True)

    # NOTE: "You are using a CUDA device ('NVIDIA GeForce RTX 3090') that has Tensor Cores. To properly utilize them, you should set `torch.set_float32_matmul_precision('medium' | 'high')` which will trade-off precision for performance." For more details, read https://pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision
    # torch.set_float32_matmul_precision('high')
    # NOTE: "Only" use when input sizes are constant. Check https://discuss.pytorch.org/t/what-does-torch-backends-cudnn-benchmark-do/5936
    # Dropping the last batch might not be necessary: https://discuss.pytorch.org/t/if-i-set-torch-backends-cudnn-benchmark-true-should-i-also-set-drop-last-in-dataloader/137860
    torch.backends.cudnn.benchmark = True

    logger = False  # When set to False, the default PyTorch Lightning logger is disabled.
    if not config["mode"] in ["debug", "profile"]:
        logger = TensorBoardLogger(config["output_dir"], name=config["experiment"], version=config["run_id"])
        hparams = prepare_params_for_logging(config)
        logger.log_hyperparams(hparams)

    profiler = None
    if config["profiler"]["enable"]:
        profiler_path = Path(config["output_dir"]) / f"{config['experiment']}/{config['run_id']}"
        profiler = PyTorchProfiler(
            dirpath=profiler_path,
            filename="profile",
            schedule=torch.profiler.schedule(**config["profiler"]["schedule_params"]),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(str(profiler_path)),
            **config["profiler"]["params"],
        )
        # profiler = AdvancedProfiler(dirpath=profiler_path, filename="profile")
        # profiler = SimpleProfiler(dirpath=profiler_path, filename="profile")

    # ==================================================
    # Data Preparation
    # ==================================================
    # Skip patient 355 due to an inconsistent segmentation mask filename.
    observations = [obs for obs in Path(config["data_path"]).iterdir() if obs.is_dir() and not obs.name.endswith("355")]
    random.shuffle(observations)
    train_idx = int(config["train_size"] * len(observations))
    train_obs, val_obs = observations[:train_idx], observations[train_idx:]

    train_transforms = get_transforms(config["train_transforms"])
    train_dataset = Dataset(observations=train_obs, transforms=train_transforms)
    train_loader = torch.utils.data.DataLoader(train_dataset, collate_fn=collate_fn, **config["train_loader"])

    val_transforms = get_transforms(config["val_transforms"])
    val_dataset = Dataset(observations=val_obs, transforms=val_transforms)
    val_loader = torch.utils.data.DataLoader(val_dataset, collate_fn=collate_fn, **config["val_loader"])

    if config["trainer"].get("overfit_batches"):
        # When overfitting on a training batch, we validate on the training data itself.
        # This ensures validation metrics correctly reflect the model's ability to learn those batches.
        val_loader = train_loader

    # ==================================================
    # Model initialization
    # ==================================================
    model = get_model(**config["model"])

    # When the number of epochs is small, compiling the model might not be worth it.
    model = torch.compile(model, **config["compile"])

    # ==================================================
    # Training Preparation
    # ==================================================
    loss_fn = get_loss(**config["loss"])
    eval_fn = get_eval_metric(**config["eval_metric"])

    lit_model = LitModel(model, loss_fn, eval_fn, config["optimizer"], config["scheduler"])

    callbacks = []
    if config["trainer"]["enable_checkpointing"]:
        checkpoint_callback = ModelCheckpoint(
            dirpath=f"{config['output_dir']}/{config['experiment']}/{config['run_id']}/checkpoints",
            filename=f"{{epoch:03d}}-{{{config['checkpoint']['monitor']}:.2f}}",
            **config["checkpoint"],
        )
        callbacks.append(checkpoint_callback)

    if config["lr_monitor"]["enable"]:
        callbacks.append(LearningRateMonitor(**config["lr_monitor"]["params"]))

    if config["early_stopping"]["enable"]:
        callbacks.append(EarlyStopping(**config["early_stopping"]["params"]))

    trainer = pl.Trainer(callbacks=callbacks, logger=logger, profiler=profiler, **config["trainer"])

    # ==================================================
    # Training Process
    # ==================================================
    trainer.fit(
        lit_model, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=config.get("ckpt_path")
    )


if __name__ == "__main__":
    train()
