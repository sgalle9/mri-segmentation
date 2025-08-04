from pathlib import Path

import nibabel as nib
import numpy as np
import torch


class Dataset(torch.utils.data.Dataset):
    def __init__(self, observations: list[str | Path], transforms=None):
        self.observations = observations
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(self, idx: int):
        observation = self.observations[idx]

        # Load the T1-CE and FLAIR volumes, stack them as 'channels' (C),
        # and reorder the axes to (slices, C, H, W).
        mri_t1ce = nib.load(observation / f"{observation.name}_t1ce.nii").get_fdata()
        mri_flair = nib.load(observation / f"{observation.name}_flair.nii").get_fdata()
        imgs = np.moveaxis(np.stack((mri_t1ce, mri_flair), axis=0), -1, 0)

        # Load the segmentation mask, remap label 4 to the unused value 3,
        # and reorder the axes to (slices, H, W).
        labels = nib.load(observation / f"{observation.name}_seg.nii").get_fdata()
        labels[labels == 4] = 3
        labels = np.moveaxis(labels, -1, 0)

        if self.transforms is not None:
            imgs, labels = self.transforms(imgs, labels)

        return imgs, labels


def collate_fn(batch: list):
    """Collate samples by treating each slice as an independent sample.

    Since the model is 2D, this function combines the batch and slice
    dimensions to create tensors of shape (batch_size * slices, C, H, W).
    """
    images, labels = zip(*batch)
    images = torch.concat(images)
    labels = torch.concat(labels)

    return images, labels


class TestDataset(torch.utils.data.Dataset):
    def __init__(self, path: str | Path, transforms=None):
        self.observations = [obs for obs in Path(path).iterdir() if obs.is_dir()]
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.observations)

    def __getitem__(self, idx: int):
        observation = self.observations[idx]

        mri_t1ce = nib.load(observation / f"{observation.name}_t1ce.nii").get_fdata()
        mri_flair = nib.load(observation / f"{observation.name}_flair.nii")
        affine = mri_flair.affine  # Needed to save the prediction with the correct spatial orientation.
        mri_flair = mri_flair.get_fdata()
        imgs = np.moveaxis(np.stack((mri_t1ce, mri_flair), axis=0), -1, 0)

        if self.transforms is not None:
            imgs = self.transforms(imgs)

        return observation, affine, imgs


def test_collate_fn(batch: list):
    observations, affines, images = zip(*batch)
    images = torch.concat(images)

    return observations, affines, images
