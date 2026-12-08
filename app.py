import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from tensorflow.keras.models import model_from_json
from tensorflow.keras.preprocessing import image
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)

# ===============================
# Upload Folder Setup
# ===============================
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# ===============================
# Load Model (Fix softmax_v2 error)
# ===============================
with open("model_dense.json", "r") as json_file:
    loaded_model_json = json_file.read()

model = model_from_json(
    loaded_model_json,
    custom_objects={'softmax_v2': tf.nn.softmax}
)

WEIGHTS_PATH = "model_dense.weights.h5"
WEIGHT_PARTS = [f"{WEIGHTS_PATH}.part{i}" for i in range(1, 5)]
if not os.path.isfile(WEIGHTS_PATH):
    if not all(os.path.isfile(part) for part in WEIGHT_PARTS):
        raise FileNotFoundError("The model weights file or all four weight parts are required.")
    with open(WEIGHTS_PATH, "wb") as combined:
        for part_path in WEIGHT_PARTS:
            with open(part_path, "rb") as part:
                while chunk := part.read(1024 * 1024):
                    combined.write(chunk)

model.load_weights(WEIGHTS_PATH)
print("Model loaded successfully!")

# ===============================
# Class Labels (EDIT IF NEEDED)
# ===============================
class_names = ['Cescospora Leaf Spot','Golden Mosaic','Healthy Leaf']
# ===============================
# Prediction Function
# ===============================
def predict_label(img_path):
    img = image.load_img(img_path, target_size=(150,150))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    predicted_class = np.argmax(prediction)
    confidence = np.max(prediction)

    probabilities = prediction[0] * 100

    return (
        class_names[predicted_class],
        round(float(confidence)*100, 2),
        list(zip(class_names, probabilities))
    )

# ===============================
# Routes
# ===============================
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():

    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']

    if file.filename == '':
        return "No selected file"

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    label, confidence, probabilities = predict_label(filepath)

    return render_template(
        'output.html',
        prediction=label,
        confidence=confidence,
        img_path=filepath,
        probabilities=probabilities
    )

if __name__ == "__main__":
    app.run(debug=True)
