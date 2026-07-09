import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from tensorflow.keras.models import load_model

from data_loader import load_dataset


activity_names = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]


X_train, X_test, y_train, y_test = load_dataset()


model = load_model("models/lstm_har_model.keras")


y_pred = model.predict(X_test)


y_pred = np.argmax(y_pred, axis=1)


accuracy = accuracy_score(y_test, y_pred)

print("=" * 50)
print("Test Accuracy :", accuracy)
print("=" * 50)


print("\nClassification Report\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=activity_names
    )
)


print("\nConfusion Matrix\n")

print(confusion_matrix(y_test, y_pred))