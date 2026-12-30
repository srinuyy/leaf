import base64, io, json, pathlib
import numpy as np
from flask import Flask, render_template, request
from PIL import Image, ImageOps

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

HERE = pathlib.Path(__file__).parent
MODEL, CLASSES = HERE / "leaf_model.keras", HERE / "classes.json"
_cache = None

def load():
    global _cache
    if _cache is None:
        import tensorflow as tf
        _cache = tf.keras.models.load_model(MODEL), json.loads(CLASSES.read_text())
    return _cache

def predict(img):
    model, classes = load()
    x = np.array(img.resize((224, 224)), dtype="float32")[None]
    probs = model.predict(x, verbose=0)[0]
    matches = []
    for i in probs.argsort()[::-1][:3]:
        plant, _, disease = classes[i].partition("___")
        matches.append(dict(plant=plant.replace("_", " "),
                            disease=disease.replace("_", " ").strip(),
                            score=round(float(probs[i]) * 100, 1)))
    return matches

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/upload", methods=["GET", "POST"])
def upload():
    ctx = {}
    if not (MODEL.exists() and CLASSES.exists()):
        ctx["error"] = "Model files are missing. Put leaf_model.keras and classes.json next to app.py."
    elif request.method == "POST":
        try:
            img = ImageOps.exif_transpose(Image.open(request.files["photo"].stream)).convert("RGB")
        except Exception:
            ctx["error"] = "That file is not a readable image. Choose a JPG or PNG photo."
        else:
            ctx["matches"] = predict(img)
            img.thumbnail((500, 500))
            buf = io.BytesIO()
            img.save(buf, "JPEG")
            ctx["preview"] = base64.b64encode(buf.getvalue()).decode()
    return render_template("upload.html", **ctx)

if __name__ == "__main__":
    app.run()
