# Generate 2D point clouds with an EM-fitted Gaussian mixture

Blue points are synthetic training data; orange points are generated. The terminal reports the initial and final log likelihood.

![Generated preview](sample.svg)

## Run

Python 3.10+; no GPU or external model weights required.

```sh
python -m pip install -r requirements.txt
python generate.py --seed 42 --output mixture.svg
python -m unittest -v
```

This educational implementation was prepared with AI assistance and uses no private training data. MIT licensed.
