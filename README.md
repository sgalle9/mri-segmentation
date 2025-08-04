# Brain Tumor Segmentation from MRIs

This project focuses on the semantic segmentation of brain tumors from multi-modal MRI scans. The objective is to delineate three distinct glioma sub-regions: the whole tumor (WT), the tumor core (TC), and the enhancing tumor (ET). These regions can be derived from the ground truth labels, which identify the necrotic and non-enhancing tumor core (label `1`), the peritumoral edema (label `2`) and the enhancing tumor (label `3`).

A 2D U-Net architecture was employed for this segmentation task. MRI slices were processed individually.

Training and evaluation were performed using the [BraTS 2020 Challenge](https://www.med.upenn.edu/cbica/brats2020/tasks.html#Task1BrainTumorSegmentationinMRIscans1) dataset.


## Setup

1. **Clone the repository:**
    ```bash
    git clone https://github.com/sgalle9/mri-segmentation.git
    cd mri-segmentation
    ```

2.  **Install the dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

3.  **Download and prepare the data:**

    - The dataset can be found [here](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation).
    - Place both the `BraTS2020_TrainingData` and `BraTS2020_ValidationData` folders inside `./data`.


## Training

1.  **Configure:** Modify the training parameters in `configs/train.yaml`.

2.  **Run training:**

    ```bash
    python train.py -c configs/train.yaml
    ```

    Outputs, including model checkpoints, logs, and a copy of the configuration file, will be saved to `<output_dir>/<experiment>/<run_id>`.

3. **Monitor with TensorBoard**: To visualize logs and monitor the training progress, launch TensorBoard.

    ```bash
    tensorboard --logdir <output_dir>/<experiment>
    ```


## Testing

1.  **Prepare artifacts:** For testing, you need the model checkpoint (`.ckpt`) from your training run and the corresponding `.yaml` configuration file used to generate it.

2.  **Configure:** Modify the testing parameters in `configs/test.yaml`.

3.  **Run testing:**

    ```bash
    python test.py -c configs/test.yaml
    ```