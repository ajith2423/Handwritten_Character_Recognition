from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os

app = Flask(__name__)

model = load_model("handwritten_model.h5")

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        file = request.files["image"]

        filepath = os.path.join("static", file.filename)

        file.save(filepath)

        img = cv2.imread(filepath, 0)

        img = cv2.resize(img, (28,28))

        img = img / 255.0

        img = img.reshape(1,28,28,1)

        pred = model.predict(img)

        prediction = np.argmax(pred)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)