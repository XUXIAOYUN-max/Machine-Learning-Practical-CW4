# MLP Coursework 4 Group56

This repository contains the code and notebooks for the CamVid semantic segmentation coursework, with a focus on improving small-object performance for `LaneMarking`, `Car_Bus`, and `Pedestrian`.

## Project structure

- [basemodel.ipynb](basemodel.ipynb): baseline `UNet(width=32, bilinear=True)` training on `CamVid/sunny`, validation-time small-object scoring, and saving both the best validation-loss checkpoint and the best small-object checkpoint.
- [small_object_ablation_and_evaluation.ipynb](small_object_ablation_and_evaluation.ipynb): baseline small-object test analysis, improved-model training, validation-set comparison across strategies, sunny test evaluation for all trained models, qualitative visualisation, and cloudy auxiliary testing.
- [unet.py](unet.py): baseline UNet definition used by the baseline model and the non-CBAM improved models.
- [dataset.py](dataset.py): CamVid loading, `32 -> 14` class mapping, label conversion, resizing, and image preprocessing.
- [eval_object_metrics.py](eval_object_metrics.py): object-level `small/large` evaluation with connected components and IoU matching.
- [data_augmentation.py](data_augmentation.py): synchronous augmentation utilities for image/mask pairs.
- [requirements.txt](requirements.txt): Python package requirements installed by `setup.sh`.
- [setup.sh](setup.sh): one-shot environment setup script for this repository.


## Suggested run order

1. Set up the environment.
   - Run `bash setup.sh` from the project root.
   - The script uses the current repository directory automatically. You can also override it with `PROJECT_DIR=/path/to/repo bash setup.sh`.
   - `setup.sh` expects Python `3.11.x`, creates `.venv`, installs `requirements.txt`, installs PyTorch `2.5.1` with CUDA `12.1` wheels, and registers a Jupyter kernel.
2. Run [basemodel.ipynb](basemodel.ipynb).
   - This trains the baseline UNet on `CamVid/sunny`.
   - It saves `unet_baseline_sunny_model.pt` (best validation loss) and `unet_baseline_sunny_model_smallobj.pt` (best validation small-object score).
3. Run [small_object_ablation_and_evaluation.ipynb](small_object_ablation_and_evaluation.ipynb).
   - This notebook first reloads the baseline checkpoint for baseline small-object test analysis.
   - It then trains the improved strategies, compares them on the validation split, evaluates all six models on the `sunny` test split, generates qualitative visualisations, and finally runs the auxiliary `cloudy` test.

## Dataset usage

- `CamVid/sunny`
  - Main dataset for training, validation, and primary test evaluation.
  - Used for baseline training, improved-model training, validation-based model selection, baseline failure-case analysis, sunny test reporting, and qualitative visualisation.
- `CamVid/cloudy`
  - Auxiliary generalisation dataset.
  - Not used for training or model selection.
  - Used only to compare the baseline and final best model under a weather shift.

## Result interpretation

- Validation results:
  - Used for model selection.
  - The primary selection criterion is the average `small-object F1` over `LaneMarking`, `Car_Bus`, and `Pedestrian`.
  - `Small Precision` and `Small Recall` are used as supporting indicators.
  - The validation comparison notebook section evaluates the baseline plus the five improved strategies.
- Sunny test results:
  - Used for full test-set evaluation after training.
  - The notebook computes `Global Accuracy`, `Mean IoU`, and object-level `small/large` metrics for all six models on `CamVid/sunny/test`.
  - In downstream reporting, the main narrative can still focus on the original baseline versus the validation-selected final best model.
  - Prediction visualisations are also written to `vis_results/`.
- Baseline small-object test analysis:
  - The start of the improvement notebook runs the saved baseline model on `CamVid/sunny/test`.
  - It computes object-level metrics for the three target classes and visualises failure cases with many missed target-class pixels.
- Cloudy auxiliary results:
  - Used only as supporting evidence for cross-weather generalisation.
  - Compare the baseline and final best model only.
  - The final-best cloudy evaluation prefers the `_smallobj.pt` checkpoint if it exists.

## Checkpoints

- Baseline training saves:
  - `unet_baseline_sunny_model.pt`
- Improved-model training saves both best-validation-loss and best-small-object variants by appending `_smallobj.pt` to the base checkpoint name.
- In the evaluation sections of [small_object_ablation_and_evaluation.ipynb](small_object_ablation_and_evaluation.ipynb), improved-model loading prefers the `_smallobj.pt` checkpoint when available and falls back to the base `.pt` checkpoint otherwise.

## Notes

- The baseline notebook should be run before the improvement notebook because [small_object_ablation_and_evaluation.ipynb](small_object_ablation_and_evaluation.ipynb) reloads the saved baseline checkpoint.
- Some later evaluation cells in [small_object_ablation_and_evaluation.ipynb](small_object_ablation_and_evaluation.ipynb) assume earlier CBAM model-definition cells have already been executed in the same notebook session.
- The notebook uses `CamVid/sunny` as the only training source. `CamVid/cloudy` is strictly an auxiliary test set.
