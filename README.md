# Cross-Dataset Generalization of Deep Learning Models for Skin Lesion Classification

Special Project in Computer Engineering

## Project overview

The project trains EfficientNet-B0 on HAM10000 dermoscopic images to distinguish melanoma from nevi. It evaluates the trained models on a held-out HAM10000 split and on PH² images acquired at a different center. The research question is whether photometric augmentation and inverse-frequency class weighting improve AUROC on PH².

This source release accompanies the project report. Download both datasets to reproduce the experiments. The repository includes the completed experiment artifacts and checkpoints under runs.

## 1. Set up Python

Run the commands in PowerShell from the project directory. Use Python 3.11 or 3.12.

~~~powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

The code runs on a CPU or on an NVIDIA GPU with a compatible CUDA-enabled PyTorch installation. The full study takes longer on a CPU. The first training run with the default settings downloads pretrained ImageNet weights.

## 2. Prepare the datasets

Obtain the datasets from the sources below before preparing manifests. Regenerate the manifests if you move the project because they contain absolute image paths.

- To restore HAM10000, download HAM10000_images_part_1.zip, HAM10000_images_part_2.zip, and HAM10000_metadata.tab or the original CSV. Extract both archives into data/ham and place the metadata file there. The archives total about 2.77 GB. [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T)
- To restore PH², extract the archive into data/ph2 with the original PH2_dataset annotation file and the dermoscopic images. The script searches subdirectories. The project used the Kaggle mirror that follows the original archive structure. [Universidade do Porto](https://www.fc.up.pt/addi/ph2%20database.html) · [Kaggle mirror](https://www.kaggle.com/datasets/spacesurfer/ph2-dataset)

~~~powershell
& .\.venv\Scripts\python.exe prepare.py
~~~

If only HAM10000 is available, prepare.py supports --source-only for generating source manifests. The completed study protocol uses both datasets.

The included near_duplicate_review.csv records the seven pairs reviewed in the project. After preparing the manifests, confirm that the review matches data/manifests/near_duplicate_candidates.csv, then copy it to data/manifests/near_duplicate_review.csv. Review each new pair visually before external evaluation. Record one decision per pair in near_duplicate_review.csv using the columns ph2_image, ham_image, and decision. Use keep for distinct lesions and exclude for the same lesion. Record the reason in the notes column. The evaluator drops any PH² image with an exclude decision.

## 3. Reproduce the completed study

The completed study uses a frozen ImageNet-pretrained EfficientNet-B0 encoder and trains four classification-head variants with three matched seeds. The defaults use 128×128 inputs and 12 epochs. Feature extraction uses the CPU. The runner completes training before evaluation.

~~~powershell
& .\.venv\Scripts\python.exe frozen_study.py --out runs/reproduction
& .\.venv\Scripts\python.exe compare.py runs/reproduction
~~~

The first command creates model checkpoints, predictions and visualizations. It reuses cached embeddings and finished checkpoints when resumed with the same manifests and settings. Select a new output directory if you change the data or configuration.

## 4. Read the results

After running the scripts, look in the output directory you selected. The paths below use the study directory as an example.

- runs/study/summary.csv reports the mean and sample standard deviation for each arm and cohort.
- runs/study/paired_differences.csv reports internal-to-external performance gaps and paired differences from Baseline.
- runs/study/external_paired_bootstrap.json reports the paired PH² AUROC difference and its bootstrap interval.
- runs/study/auroc.png compares AUROC across the two test cohorts.
- Each model directory includes the checkpoint, training log, separate predictions and metrics for both test cohorts, confusion matrices and Grad-CAM overlays.

The earlier one-epoch pilot is in runs/pilot. The supplementary experiment trains every model layer. Its design and results appear separately in REPORT.md.

## 5. Reproduce the supplementary end-to-end study

This run trains every EfficientNet-B0 layer for one epoch with 96×96 inputs, batch size 32, four intervention arms and three matched seeds.

~~~powershell
.\run-study.ps1 -Python .\.venv\Scripts\python.exe -Epochs 1 -Batch 32 -Size 96 -RunDir runs/fine-tuning-reproduction
~~~

This command saves checkpoints, evaluation tables and figures in runs/fine-tuning-reproduction. The end-to-end and frozen-encoder studies use different input sizes and training budgets. Compare intervention arms within the same study.

## 6. Run the single-image demo

After reproducing the end-to-end study, run the demo from the project directory with a local dermoscopic image:

~~~powershell
& .\.venv\Scripts\python.exe demo.py "path-to-image.jpg" --checkpoint runs/fine-tuning-reproduction/combined-17/best.pt
~~~

Replace path-to-image.jpg with the path to your image. The demo uses the Combined fine-tuning checkpoint for seed 17 and its original validation-selected threshold. It prints the predicted class, melanoma score, and threshold. The score is the model's softmax output. This research demo is for the melanoma-versus-nevus task on dermoscopic images.

## Repository contents

This repository includes code, documentation, the presentation, trained checkpoints, numerical results and aggregate charts. Obtain the original datasets from their linked sources. The local data, environment, example images and generated feature caches are stored outside the repository.
