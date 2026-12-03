# Cross-Dataset Generalization of Deep Learning Models for Skin Lesion Classification

Special Project in Computer Engineering · Research report

## Abstract

This study evaluates whether source-only photometric augmentation and inverse-frequency loss weighting improve the external performance of a melanoma-versus-nevus classifier with a frozen, ImageNet-pretrained EfficientNet-B0 encoder. Four arms were run with three matched seeds on lesion-grouped HAM10000 data and evaluated on HAM10000 and the separate PH² cohort. Mean PH² AUROC was 0.837 for Baseline and 0.775 for Combined, a paired difference of -0.062 (95% PH² bootstrap interval [-0.104, -0.030]). Baseline had the highest mean PH² AUROC. The comparison characterizes external transfer on one independent image collection. A supplementary end-to-end study trained every layer and measured mean PH² AUROC of 0.792 for Baseline and 0.897 for Combined.

## Research question and motivation

Dermoscopic images from different collections can vary in acquisition hardware, illumination, patient selection and label verification. A classifier evaluated on a split from its training collection may behave differently on a new collection. Can a small, fixed training intervention improve external discrimination under an identical architecture, source split and training budget? Photometric perturbations target acquisition-related variation and inverse-frequency loss weighting addresses the unequal number of melanoma and nevus images. Either change can also degrade performance, for example by distorting useful colors or shifting the distribution of scores.

## Literature review for 2025–2026

| Study | Data and method | Reported result | Relevance and limitations |
| --- | --- | --- | --- |
| Dual-branch framework, 2025 | EfficientNet-based segmentation and DenseNet/transformer classification across dermoscopy benchmarks including HAM10000 and PH² | Reported PH² validation accuracy of 99.00% for three classes | The reported training and validation setting and label space differ from an untouched binary external test. [Article](https://doi.org/10.1038/s41598-025-21783-z) |
| Bouzid et al., 2026 | ConvNeXt-Tiny with MixUp and dual-pass overlap auditing. HAM10000, ISIC-2019, Derm7pt and sequestered PH² were used for distinct roles. | PH² AUROC 0.920 and AUPRC 0.788 on the paper's 190-image cohort | This is close prior work. Our narrower experiment evaluates generic illumination/color perturbations and inverse-frequency weighting on a fixed EfficientNet-B0 source-only protocol. [Article](https://doi.org/10.1038/s41598-026-81479-w) |
| Cross-device reliability audit, 2026 | Four-class multimodal classifier developed on HAM10000 and Derm7pt and transferred to PAD-UFES-20 smartphone images | Mean macro-F1 fell from 74.27% to 54.92% across five seeds | Modality, acquisition and diagnosis distribution changed together. The project uses two dermoscopic cohorts and a shared binary label space. [Article](https://pmc.ncbi.nlm.nih.gov/articles/PMC13702939/) |
| Kozachok et al., 2026, preprint | ConvNeXt-Large and a search over augmentation policies using ISIC and Derm7pt sources | The best mixed policy improved AUROC by 0.053 on an expanded pool from held-out sources. | The authors flag that policy selection and evaluation used the same sources. The project fixes augmentation before evaluating PH². [Preprint](https://arxiv.org/abs/2607.26765) |
| Interpretable multimodal fusion, 2026 | Dermoscopy and patient metadata on HAM10000 with Grad-CAM analysis | The authors observed residual confusion among NV, MEL and BKL. | The single retrospective dataset leaves external transfer unresolved for that model. [Article](https://doi.org/10.3389/fmed.2026.1871689) |
| Calibrated selective referral, 2026 | HAM10000 lesion-level audit, temperature scaling and related-domain ISIC 2018 evaluation | The study assessed referral and calibration after source-only selection. | The authors emphasize that perceptual-hash review alone cannot establish clinical cohort independence. [Article](https://doi.org/10.1038/s41598-026-64721-3) |

The contribution is a controlled undergraduate experiment on the effect of two specified interventions in this protocol. Related work already demonstrates cross-dataset evaluation and augmentation. Differences in targets, cohort composition and selection rules prevent direct leaderboard comparisons.

## Data and split

- HAM10000 contributes images with diagnoses mel and nv. The full release reports 1,113 mel and 6,705 nv images before project filtering. Source lesions are grouped by lesion_id and stratified by binary class in a 70/15/15 development, validation and internal-test split. Grouping controls multiple images per lesion. The split is fixed across all model seeds. [Dataset publication](https://doi.org/10.1038/sdata.2018.161) · [Data release](https://doi.org/10.7910/DVN/DBW86T)
- PH² contributes 40 melanomas and 160 common or atypical nevi before auditing. Both types of nevi map to nv. PH² images and labels are used for evaluation and overlap auditing. The same PH² cohort also served as the external set for the earlier pilot. [Official PH² description](https://www.fc.up.pt/addi/ph2%20database.html)
- SHA-256 hashes of decoded RGB pixels detect exact copies. A 64-bit difference hash flags potential cross-cohort matches for visual review at Hamming distance of four or less. The audit can miss transformed copies. Record all counts and exclusions. Patient-level independence cannot be checked from lesion identifiers alone.

## Data preparation results

| Cohort | Images | Lesion groups | Melanoma images |
| --- | ---: | ---: | ---: |
| HAM10000 train | 5,456 | 4,213 | 768 |
| HAM10000 validation | 1,182 | 902 | 172 |
| HAM10000 internal test | 1,178 | 902 | 173 |
| PH² external test | 200 | 200 | 40 |

Two exact copies were removed from the source image set. No exact source-to-external pixel matches were found. Seven cross-cohort pairs had a difference-hash distance of four. Visual comparison of lesion contours and pigmentation found no matching lesion among these seven pairs. All 200 external records were retained. The pair-level decisions are in data/manifests/near_duplicate_review.csv.

## Methods

All four arms use an ImageNet-pretrained EfficientNet-B0 encoder with frozen weights, 128×128 RGB inputs and ImageNet normalization. Only the dropout and linear classification head is used during classifier training, with optimization restricted to the linear layer parameters. To make the full comparison feasible on CPU, this replaces the original plan to fine-tune the complete network at 224×224. Each arm uses all 5,456 source training images and the same 1,182-image source validation set.

A fixed transform seed of 101 generates one pair of training views per source image. The views share the same horizontal and vertical flip draws. The second view additionally permits photometric perturbation with probability 0.8. Both feature sets are encoded once and reused for all epochs and seeds. This controls geometry and the number of images across arms. The seeds 17, 29 and 43 control head initialization, dropout and minibatch order. Each head uses AdamW with learning rate 0.0003, batch size 64 and 12 epochs. The earliest checkpoint attaining the best source-validation AUROC is retained. The source-validation ROC supplies the decision threshold with the lowest false-positive rate among thresholds attaining at least 90% source-validation sensitivity.

| Arm | Inverse-frequency cross-entropy | Photometric augmentation |
| --- | --- | --- |
| Baseline | Off | Off |
| Weighted | On | Off |
| Photometric | Off | On |
| Combined | On | On |

Loss weights use only the training counts. Photometric augmentation uses brightness and contrast 0.25, saturation 0.20 and hue 0.04 jitter, with occasional autocontrast. It is applied only during training. Model checkpoints and thresholds are frozen before PH² evaluation. The pipeline records hashes for the model and input manifests.

## Evaluation

The primary endpoint is external AUROC, expressed as the combined-minus-baseline difference by matched seed. Secondary metrics include average precision, balanced accuracy, macro-F1, sensitivity, specificity and the internal-minus-external AUROC gap. We summarize the paired per-seed values and mean ± sample standard deviation. Seed variation measures training variability on these fixed datasets. The evaluation generates confusion matrices and two predetermined Grad-CAM examples per cohort and run, one for each true label. A heatmap is an attribution visualization for the melanoma score and provides limited evidence about model reasoning.

## Pilot results

A CPU pilot used ImageNet-initialized weights, 384 stratified source training images, 128 source validation images, 96×96 inputs, one epoch and seed 17. It compared the Baseline and Combined configurations on the same full internal and external test cohorts. The checkpoint and each decision threshold were selected using only the pilot validation set. Outputs, model weights and Grad-CAM images are in runs/pilot.

| Arm | HAM10000 test AUROC | PH² AUROC | PH² average precision | PH² sensitivity | PH² specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.775 | 0.637 | 0.293 | 97.5% | 5.0% |
| Combined | 0.853 | 0.778 | 0.556 | 95.0% | 13.8% |

The external AUROC difference was +0.141. The observed internal-to-external AUROC gap fell from 0.137 to 0.075. External specificity remained low for both methods at their source-selected thresholds. The single-seed result is preliminary and cannot isolate the effects of augmentation and weighting.

## Full study results

All 12 models completed training. Each was evaluated on 1,178 held-out HAM10000 images and 200 PH² images. AUROC and average precision are reported as mean ± sample standard deviation over the three matched training seeds. Sensitivity and specificity are means at the validation-selected operating points.

| Arm | HAM10000 AUROC | PH² AUROC | PH² average precision | PH² sensitivity | PH² specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.912 ± 0.001 | 0.837 ± 0.008 | 0.709 ± 0.016 | 95.0% | 16.9% |
| Weighted | 0.909 ± 0.001 | 0.813 ± 0.013 | 0.672 ± 0.020 | 95.0% | 13.1% |
| Photometric | 0.910 ± 0.001 | 0.801 ± 0.007 | 0.634 ± 0.022 | 95.0% | 17.5% |
| Combined | 0.907 ± 0.002 | 0.775 ± 0.009 | 0.603 ± 0.013 | 95.0% | 14.6% |

| Training seed | PH² Baseline AUROC | PH² Combined AUROC | Paired difference |
| ---: | ---: | ---: | ---: |
| 17 | 0.843 | 0.783 | -0.060 |
| 29 | 0.840 | 0.775 | -0.065 |
| 43 | 0.828 | 0.766 | -0.062 |

Combined lowered mean PH² AUROC by 0.062 relative to Baseline. Baseline had higher PH² AUROC at all three paired seeds. The stratified paired bootstrap sampled PH² lesions within each class, reused each draw across variants and seeds, and averaged the differences across seeds. The 95% percentile interval was [-0.104, -0.030] across 2,000 draws, conditional on the fitted checkpoints. The interval reflects uncertainty from the finite PH² cohort. Seed standard deviations separately describe variation from fitting the classifier heads.

![Mean internal and external AUROC by arm](runs/study/auroc.png)

## Discussion

The Weighted-only and Photometric-only arms changed mean external AUROC by -0.024 and -0.036, respectively, relative to Baseline. Baseline had the highest mean PH² AUROC (0.837). The combined intervention changed mean internal AUROC by -0.005. The mean internal-to-external AUROC gap was 0.075 for Baseline and 0.132 for Combined.

Operating-point performance varied across variants. On PH², the Combined sensitivity and specificity were 95.0% and 14.6%. Thresholds were selected for sensitivity on source validation data. The external metrics show how those operating points transferred without recalibration.

PH² includes 40 melanoma cases from one acquisition site, and the reported difference may vary across sites and additional diagnoses. The fixed encoder, 128×128 inputs and fixed augmentation views limit the conclusions to this transfer-learning setup. The preliminary pilot used a different training and resolution budget and evaluated the same external cohort. The later switch to a frozen encoder addressed CPU runtime, so this study is an external comparison under the revised protocol, with PH² previously seen during the pilot evaluation. The study evaluates retrospective discrimination and a fixed operating point on dermoscopic images.

## Supplementary end-to-end fine-tuning study

This experiment trains every EfficientNet-B0 layer on all 5,456 HAM10000 training images. The four intervention arms use matched seeds 17, 29 and 43, 96×96 inputs, batch size 32, ImageNet initialization and one epoch of AdamW at a learning rate of 0.0003. Training augmentation is sampled as each image is loaded. Classification thresholds are selected on all 1,182 HAM10000 validation images using the same source-sensitivity rule. All 12 models were trained before evaluating the 1,178-image HAM10000 internal test and 200-image PH² external test cohorts. PH² was evaluated previously in the pilot and the frozen-encoder study. It was kept outside optimization and threshold selection.

| Arm | HAM10000 AUROC | PH² AUROC | PH² average precision | PH² sensitivity | PH² specificity |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.908 ± 0.003 | 0.792 ± 0.077 | 0.626 | 79.2% | 50.2% |
| Weighted | 0.907 ± 0.002 | 0.824 ± 0.051 | 0.648 | 85.0% | 53.5% |
| Photometric | 0.893 ± 0.006 | 0.892 ± 0.016 | 0.760 | 90.8% | 62.9% |
| Combined | 0.909 ± 0.006 | 0.897 ± 0.035 | 0.810 | 90.0% | 60.8% |

AUROC is mean ± sample standard deviation across seeds. The other metrics are means at the source-selected thresholds.

| Seed | PH² Baseline AUROC | PH² Combined AUROC | Paired difference |
| ---: | ---: | ---: | ---: |
| 17 | 0.832 | 0.936 | +0.103 |
| 29 | 0.703 | 0.888 | +0.185 |
| 43 | 0.841 | 0.868 | +0.027 |

Mean PH² AUROC was 0.792 for Baseline and 0.897 for Combined. The mean paired difference was +0.105, with a 95% paired bootstrap interval of [0.055, 0.154] using 2,000 lesion resamples conditional on the fitted checkpoints. The interval stays above zero. Combined outperformed Baseline at all three paired seeds and had the highest mean PH² AUROC among the four arms.

The frozen-encoder study used 128×128 images, fixed training views and 12 head-training epochs. The end-to-end study used 96×96 images, online augmentation and one epoch. Comparisons between the two studies therefore combine changes in resolution, augmentation schedule, training budget and parameter updates. The four intervention arms within each study share their training settings.

![Mean AUROC after end-to-end fine-tuning](runs/fine-tuning/auroc.png)

## Conclusion

On PH², the four-arm study measured a mean Combined-minus-Baseline AUROC difference of -0.062 using a frozen EfficientNet-B0 encoder. Baseline achieved the highest mean external AUROC. The study shows the observed effect of each intervention under one matched protocol. Testing on additional external cohorts would be needed to assess consistency across sites. The supplementary end-to-end study obtained PH² AUROC of 0.792 for Baseline and 0.897 for Combined after one epoch. The differing training budgets limit comparisons between studies.
