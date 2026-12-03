# Presentation and defense notes

1. **Problem.** A melanoma-versus-nevus classifier trained on one dermoscopic collection can behave differently on a new collection.
2. **Related work.** External transfer drops are documented. Bouzid et al. examined MixUp and rebalancing under a strict protocol. Our experiment asks whether two small fixed changes improve a single-source EfficientNet-B0 baseline.
3. **Datasets.** HAM10000 for development and an internal holdout. PH² for final external evaluation. Show the actual counts and exclusions from the audit.
4. **Experiment.** Explain the four arms and three matched seeds, the lesion-level split, the frozen EfficientNet-B0 encoder and the source-only checkpoint and threshold selection.
5. **Results.** Mean PH² AUROC was 0.837 for Baseline and 0.775 for Combined. The mean paired change was -0.062. Baseline had the highest mean external AUROC. Use runs/study/auroc.png.
6. **Interpretation.** Show one predetermined Grad-CAM example. Discuss sample size, visual acquisition differences and the binary label restriction.

7. **End-to-end fine-tuning.** All EfficientNet-B0 layers were trained on the full HAM10000 training split in a one-epoch, four-arm, three-seed comparison. Mean PH² AUROC was 0.792 for Baseline and 0.897 for Combined. The paired difference was +0.105.

### Anticipated questions

- **Why split by lesion?** A second image of a training lesion in the test set could inflate the reported performance.
- **Why use PH² for external evaluation?** PH² was acquired at a different center. Some ISIC releases contain images related to HAM10000, so the exact release matters for external evaluation. We also screened for exact and near-duplicate images before evaluation.
- **Why compare four training variants?** They measure the effects of class weighting alone, photometric augmentation alone, and both techniques together.
- **Why use AUROC?** It measures how well a model ranks melanoma images above nevus images across classification thresholds. We also report sensitivity and specificity at a fixed threshold selected on the validation set.
- **What if the proposed method performs worse?** Report which cohort showed a decline and whether it was consistent across training seeds.
