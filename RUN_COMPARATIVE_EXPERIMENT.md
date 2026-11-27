# Comparative YOLO11 experiment

`run_comparative_experiment.py` runs the two experiments in the protocol.

| Experiment | Training split |
| --- | --- |
| `baseline` | Original 99 training images, with no random online augmentation. |
| `augmented` | The same originals plus exactly three offline copies per image: 90° clockwise rotation, Gaussian blur sampled from `(3, 3)` / `(5, 5)`, and brightness offset sampled from `-30..-15` / `+15..+30` (396 images total). |

The validation and test splits are always the original images, so neither contains augmentation leakage. The blur and brightness values are chosen once per image using the experiment seed, making a rebuild reproducible while balancing darker and brighter samples. Both runs use a new `yolo11n.pt` instance, seed `42`, 100 epochs, image size 640, batch 16, and Ultralytics `optimizer="auto"`. Early stopping is disabled so both runs complete all 100 epochs.

After every epoch, the script calculates F1 from validation precision and recall. It copies the best checkpoint to `weights/best_f1.pt` and records its epoch and validation metrics in `best_f1_validation.json`. Only that checkpoint is evaluated on the test split; the test split is never used to select a model.

## Feature-extraction transfer learning

The standard run is full fine-tuning (`freeze=0`). To run transfer learning as **feature extraction** on YOLO11n, add `--freeze 23`. YOLO11n has layers 0–22 before its `Detect` layer 23, so this freezes the backbone/neck and trains only the detection head. Keep a distinct `--project` directory so its outputs do not mix with the full fine-tuning experiment.

```bash
python3 run_comparative_experiment.py --freeze 23 --only baseline --project runs/transfer_learning/baseline_job
```

## Paper-aligned brightness experiment

To isolate the brightness definition while retaining the existing 90° rotation and 3×3/5×5 Gaussian blur, use `paper_brightness15`. It creates a separate `dataset_augmented_brightness15/` dataset and applies a multiplicative brightness factor sampled uniformly from `0.85` to `1.15` (−15% to +15%). Existing generated datasets and runs are not replaced.

```bash
python3 run_comparative_experiment.py \
  --only augmented \
  --augmentation-profile paper_brightness15 \
  --project runs/comparative_brightness15/augmented_job
```

To test the mixed rotation interpretation, use `paper_mixed_rotation`. Each source image receives exactly one rotation copy sampled reproducibly as: 60% mild rotation uniformly from −15° to +15°, 20% clockwise 90°, and 20% counterclockwise 90°. The 60/20/20 probabilities are an explicit experimental assumption because the source paper does not publish its probabilities. Blur remains 3×3/5×5 and brightness remains −15%/+15%.

```bash
python3 run_comparative_experiment.py \
  --only augmented \
  --augmentation-profile paper_mixed_rotation \
  --project runs/comparative_mixed_rotation/augmented_job
```

Run it from the project directory after activating the Python environment containing `ultralytics`, `torch`, `opencv-python`, and `PyYAML`:

```bash
python3 run_comparative_experiment.py
```

For the first run, the script creates `dataset_augmented/` and `dataset_augmented.yaml`. To deliberately replace that generated dataset after changing a transform, run:

```bash
python3 run_comparative_experiment.py --rebuild-augmented-dataset
```

To run from tmux with a persistent log:

```bash
tmux new-session -s pothole-comparison 'python3 run_comparative_experiment.py 2>&1 | tee comparative_train.log'
```

Results are written to `runs/comparative/comparison_summary.csv` and `.json`. Each selected model is evaluated on the untouched **test** split. The summary contains IoU, precision, recall, and F1; mean IoU is calculated from true-positive greedy matches at confidence 0.25 / IoU threshold 0.50.
