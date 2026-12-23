# Image2Face3d

This project reconstructs a 3D human face from a single facial image.

- We will update instructions for running on Windows soon!

## Repository layout

- `mf_modules/` – Embeddings, feature extractors, image-to-image and video-to-animation modules.
- `renderer/` – Mesh renderer (see [renderer/README.md](renderer/README.md) and [renderer/environment.yml](renderer/environment.yml)).
- `utils/` – Camera, checkpoint, and export utilities.
- `hparams.py` – Data paths and hyperparameters.
- `trainer_tta.py` – Training script.
- `test_tta.py` – Evaluation and test-time optimization script.

## Evaluation

Configure the relevant paths in `hparams.py`, including the model checkpoint, template mesh, texture, and camera parameters.

The evaluation command is:

```bash
python test_tta.py --seed-root /path/to/seed_folder
```

### Sequence inputs

[The test script](test_tta.py) requires `--seed-root` to point to an individual seed directory.

When using `--seq-run`, also supply the following arguments:

- `--anchor-pt`: Path to the initial optimization checkpoint.
- `--frame-start`: Index of the first frame.
- `--frame-end`: Index of the last frame.

The start frame must be less than or equal to the end frame.
Both frame indices are inclusive.

Example:

```bash
python test_tta.py \
    --seed-root /path/to/seed_folder \
    --seq-run \
    --anchor-pt /path/to/anchor.pt \
    --frame-start 0 \
    --frame-end 99
```

### Optional arguments

- `--chunk-tag`: Additional tag for sequence processing.
- `--metrics-log`: Path to the evaluation metrics log.
- `--skip-log`: Path to the skipped samples log.

## Current limitations

The custom dataset loader (`loader.dataset_all`) is currently missing from the public repository. The evaluation and training scripts require this module to run.