# Image2Face3d

This project reconstructs a 3D human face from a single facial image.

- We will update instructions for running on Windows soon!

## Sequence inputs

[The test script](test_tta.py) requires `--seed-root` to point to an individual seed directory.

When using `--seq-run`, also supply the following arguments:

- `--anchor-pt`: Path to the initial optimization checkpoint.
- `--frame-start`: Index of the first frame.
- `--frame-end`: Index of the last frame.

The start frame must be less than or equal to the end frame.
Both frame indices are inclusive.