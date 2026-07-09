import os
import sys
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))

from data_loader import load_dataset

X_train, X_test, y_train, y_test = load_dataset()

model = load_model(os.path.join(BASE_DIR, "models", "lstm_har_model.keras"))

predictions = model.predict(X_test)

y_pred = np.argmax(predictions, axis=1)

labels = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]

report = classification_report(
    y_test,
    y_pred,
    target_names=labels
)

print(report)

os.makedirs(os.path.join(BASE_DIR, "results"), exist_ok=True)

with open(os.path.join(BASE_DIR, "results", "classification_report.txt"), "w") as f:
    f.write(report)

print("Classification report saved successfully.")