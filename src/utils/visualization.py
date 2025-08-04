import matplotlib.pyplot as plt


def plot_predictions(mri_slice_t1ce, mri_slice_flair, prediction, labels=None):
    """Plot MRI slices with predicted mask and optional ground truth mask."""
    if labels is not None:
        fig, axes = plt.subplots(2, 2, figsize=(8, 8))

        axes[0, 0].imshow(mri_slice_t1ce, cmap="gray")
        axes[0, 0].set_title("T1-Weighted, Post-Contrast")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(mri_slice_flair, cmap="gray")
        axes[0, 1].set_title("T2-FLAIR")
        axes[0, 1].axis("off")

        axes[1, 0].imshow(prediction)
        axes[1, 0].set_title("Prediction")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(labels)
        axes[1, 1].set_title("True Label")
        axes[1, 1].axis("off")
    else:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(mri_slice_t1ce, cmap="gray")
        axes[0].set_title("T1-Weighted, Post-Contrast")
        axes[0].axis("off")

        axes[1].imshow(mri_slice_flair, cmap="gray")
        axes[1].set_title("T2-FLAIR")
        axes[1].axis("off")

        axes[2].imshow(prediction)
        axes[2].set_title("Prediction")
        axes[2].axis("off")

    plt.tight_layout()
    # plt.show()
    return fig
