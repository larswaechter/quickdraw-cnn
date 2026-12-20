# quickdraw-cnn

A convolutional neural network that recognizes hand-drawn doodles, trained on Google's [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) dataset, plus a small web app to try it out.

<p align="center">
  <b><a href="https://quickdraw-cnn.fly.dev/">Live demo</a></b> ·
  <b><a href="https://larswaechter.dev/blog/recognizing-hand-drawn-doodles/">Blog post</a></b>
</p>

<p align="center">
  <img src="./docs/preview.png" alt="Preview" width="600" />
</p>

## How it works

1. **Training** (`cnn/`): a Keras CNN is trained on 28×28 grayscale images of 345 categories (up to 1,200 recognized drawings each, downloaded with the [`quickdraw`](https://pypi.org/project/quickdraw/) package). The trained model is exported to TensorFlow Lite.
2. **Drawing** (`webapp/`): you draw on a p5.js canvas and the strokes are recorded.
3. **Preprocessing**: the strokes are sent to the `/transform` endpoint, which crops the drawing to a square bounding box, renders it with Pillow and resizes it to 28×28.
4. **Inference**: the browser runs the `.tflite` model with TensorFlow.js and shows the top 3 predictions.

## Project structure

```
cnn/       Jupyter notebook: download data, train the CNN, export model.tflite
webapp/    FastAPI backend (/transform) and static frontend
  static/  HTML, CSS, JS, model (models/model.tflite) and class labels (scripts/labels.js)
docs/      Images used in this README
```

## Getting started

Requires Python 3.12 or newer (tested with 3.14). Run the commands from the repository root.

### Web app

```
python3 -m venv venv
source venv/bin/activate
pip install -r webapp/requirements.txt
cd webapp
uvicorn main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and start drawing.

#### Docker

```
cd webapp
docker build -t quickdraw-webapp .
docker run -p 443:443 quickdraw-webapp
```

Then open [http://localhost:443](http://localhost:443).

### Train the model

```
python3 -m venv venv
source venv/bin/activate
pip install -r cnn/requirements.txt
cd cnn
jupyter notebook
```

Open `Notebook.ipynb` and run the cells. The notebook downloads the dataset into `cnn/dataset/`, writes TensorBoard logs to `cnn/logs/` and saves models to `cnn/models/` (all git-ignored).

To use a newly trained model in the web app:

1. Copy the exported `model.tflite` to `webapp/static/models/model.tflite`.
2. If the categories changed, update `webapp/static/scripts/labels.js` (the order must match the model's output classes).

## Deployment

The web app is deployed on [Fly.io](https://fly.io) using `webapp/Dockerfile` and `webapp/fly.toml`:

```
cd webapp
fly deploy
```

## License

[MIT](./LICENSE)
