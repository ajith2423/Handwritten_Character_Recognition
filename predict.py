from tensorflow.keras.models import load_model
import cv2
import numpy as np

# Load trained model
model = load_model("handwritten_model.h5")

# Load image
img = cv2.imread("digit.png", 0)

# Resize image
img = cv2.resize(img, (28,28))

# Normalize
img = img / 255.0

# Reshape
img = img.reshape(1,28,28,1)

# Predict
prediction = model.predict(img)

print("Predicted Digit:", np.argmax(prediction))