import numpy as np
from tensorflow.keras.models import load_model
from data_loader import load_dataset

X_train, X_test, y_train, y_test = load_dataset()

model = load_model("models/lstm_har_model.keras")

activity_labels = {
    0: "Walking",
    1: "Walking Upstairs",
    2: "Walking Downstairs",
    3: "Sitting",
    4: "Standing",
    5: "Laying"
}

while True:
    try:
        sample_index = int(input(f"Enter sample index (0-{len(X_test)-1}): "))

        if 0 <= sample_index < len(X_test):
            break
        else:
            print("Invalid index. Please enter a valid number.")

    except ValueError:
        print("Please enter an integer.")

sample = X_test[sample_index]
sample = np.expand_dims(sample, axis=0)

prediction = model.predict(sample, verbose=0)
confidence = np.max(prediction) * 100

predicted_class = np.argmax(prediction)

actual_class = y_test[sample_index]

print("=" * 40)
print("Prediction Result")
print("=" * 40)
print(f"Sample Index      : {sample_index}")
print(f"Actual Activity   : {activity_labels[int(actual_class)]}")
print(f"Predicted Activity: {activity_labels[int(predicted_class)]}")

if actual_class == predicted_class:
    print("\nPrediction Correct ✅")
else:
    print("\nPrediction Wrong ❌")

print("\nPrediction Probabilities:\n")

for i, prob in enumerate(prediction[0]):
    print(f"{activity_labels[i]:20s}: {prob:.4f}")