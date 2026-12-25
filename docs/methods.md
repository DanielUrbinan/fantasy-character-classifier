# Data and methods

The four notebooks are edited research summaries based on machine, transfer-learning, final_model and CLIP_Classification. Repeated cells, installation commands, local paths and embedded image galleries were removed. Shared code now lives under src. The application and notebook import the same V1 predictor.

## What can be checked from this repository

- The eight files under results/archive preserve the original aggregate worksheet values. The decision tree workbook excludes its file-level Predictions sheet. The historical optimization tables span multiple dataset revisions and should be read separately. In the archetype grid, logistic regression uses originals and SVM uses augmented training folds, so the difference mixes two factors.
- results/repeated_cv.csv contains a rerun from the original 103 × 1280 feature matrix. Each C uses the same repeated stratified splits with seed 42, five folds and ten repeats. Scores are fractions. Standard deviation uses ddof=0. The 50 folds overlap and are not 50 independent samples. C=10 had the highest mean accuracy while C=25 had the highest macro F1.
- results/clip_v1_external.csv contains actual labels, predictions and rounded maximum scores from the saved V1 output, with file identifiers removed. The V2 notebook preserved aggregate metrics only. results/clip_summary.csv records those summaries. Accuracy is in percent and F1 is a fraction. The exact V1 accuracy is 65.625%.
- Development originally contained 34 civilians, 47 combatants and 31 creatures, including nine synthetic creatures. The CLIP development filter checked only the underscore prefix, while the files used a hyphen. The recorded 98/112 and 87/112 describe the full folder. A corrected rerun on 103 originals would produce separate results.
- The baseline depth loop previously fixed max_depth at 3. The optional rerun varies depth. Historical spreadsheets were not retroactively changed.

## Optional private input layout

```text
Dataset/
  datos-etiquetados/<story label>/<image>
  archetype_embeddings_v1.npz
  Archetypes/
    Train/<civilian|combatant|creature>/<image>
    Test/<civilian|combatant|creature>/<image>
```

Each image's direct parent supplies the class. The loader accepts JPG, JPEG, PNG and WebP. Name synthetic files with synth- or synth_ and keep them out of Test. For the original CV splits, use the original NPZ in Dataset with X, y, nombres and the Boolean es_sintetica mask. Rebuilding features from sorted files can change fold membership. Never put the private folder in the public repository.

The external evaluation reflects a small convenience sample. Before another round, define rules for ambiguous characters, group near-duplicates and related artwork by identity, freeze the prompts, and collect an untouched external set.
