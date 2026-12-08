# Automated Jute Leaf Disease Classification

A Flask application that classifies jute leaf images as Cescospora Leaf Spot, Golden Mosaic, or Healthy Leaf. It includes the model definition, trained weights, notebook, templates, styles, and sample images.

## Run locally

Install the packages listed in `requirements.txt`, then run:

```bash
python app.py
```

The model weights are stored as four numbered parts to fit GitHub's per-file upload limit. On startup, `app.py` joins them into `model_dense.weights.h5` before loading the model.
