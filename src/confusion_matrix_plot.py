import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import load_model
from data_loader import load_dataset
import numpy as np

# Load dataset
X_train, X_test, y_train, y_test = load_dataset()

# Load trained model
model = load_model("models/lstm_har_model.keras")

# Predict
y_pred = model.predict(X_test)
y_pred = np.argmax(y_pred, axis=1)

# Activity names
labels = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying"
]

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Plot
plt.figure(figsize=(10,8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()

plt.savefig("results/confusion_matrix_heatmap.png")
plt.show()

print("Confusion Matrix saved!")