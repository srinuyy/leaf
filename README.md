# Leaf Disease Detection

## 1. Train the model (Google Colab)
1. Open colab.research.google.com and make a new notebook.
2. Runtime > Change runtime type > GPU.
3. Upload train.py using the Files panel.
4. Run in a cell: `!pip install kagglehub` and then `!python train.py`
5. Download leaf_model.keras and classes.json.
6. Note your TensorFlow version: `import tensorflow as tf; print(tf.__version__)`

If the dataset download asks you to sign in, create a free Kaggle account and follow the message.

## 2. Run the app (your laptop)
1. Put leaf_model.keras and classes.json in this folder.
2. `pip install -r requirements.txt`
3. `python app.py`, then open http://127.0.0.1:5000

Use the same TensorFlow version as Colab: `pip install tensorflow==VERSION`

## How it works
MobileNetV2, pretrained on ImageNet, with a new final layer trained on 38 leaf classes (transfer learning).

## Limitations
- Knows only the crops in the dataset.
- Most training photos have plain backgrounds, so accuracy is lower on field photos.
- A photo that is not a leaf can still get a label.
