"""Train the leaf disease model. Run in Google Colab with a GPU."""
import json, pathlib, sys
import tensorflow as tf
from tensorflow.keras import layers

if len(sys.argv) > 1:
    root = pathlib.Path(sys.argv[1])
else:
    import kagglehub
    root = pathlib.Path(kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset"))

def find(name):
    for p in root.rglob(name):
        if p.is_dir():
            return p
    sys.exit(f"Folder '{name}' not found inside {root}")

opts = dict(image_size=(224, 224), batch_size=32)
train = tf.keras.utils.image_dataset_from_directory(find("train"), **opts)
valid = tf.keras.utils.image_dataset_from_directory(find("valid"), **opts)
classes = train.class_names
json.dump(classes, open("classes.json", "w"))

base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base.trainable = False

model = tf.keras.Sequential([
    layers.Input((224, 224, 3)),
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.Rescaling(1 / 127.5, offset=-1),
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(len(classes), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train.prefetch(tf.data.AUTOTUNE), validation_data=valid, epochs=5)

loss, acc = model.evaluate(valid)
print(f"Validation accuracy: {acc * 100:.2f}%")
model.save("leaf_model.keras")
print("Saved leaf_model.keras and classes.json")
