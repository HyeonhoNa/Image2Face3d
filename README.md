# Image2Face3d

- We will update instructions for running on Windows soon!

## Repository layout
- `mf_modules/` – embeddings, feature extractors, image-to-image and video-to-animation modules
- `renderer/` – mesh renderer (see `renderer/README.md` and `renderer/environment.yml`)
- `utils/` – camera and checkpoint utilities
- `hparams.py` – data paths and hyperparameters (`dataset_root`, `drv_indexed_root`, `template_mesh_path`, `texture_path`, ...)
- `trainer_tta.py`, `test_tta.py` – training and evaluation scripts

## Evaluation
Set the paths in `hparams.py`, then run:

    python test_tta.py --seed-root /path/to/seed_folder

Optional arguments: `--seq-run`, `--frame-start`, `--frame-end`, `--anchor-pt`, `--metrics-log`, `--skip-log`.
