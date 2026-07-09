import os
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from gru_model import build_gru_model
from data_loader import load_dataset

os.makedirs("models", exist_ok=True)

X_train, X_test, y_train, y_test = load_dataset()

model = build_gru_model(
    input_shape=(128,9),
    num_classes=6
)

model.compile(
    optimizer=Adam(0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "models/gru_har_model.keras",
    save_best_only=True,
    monitor="val_accuracy"
)

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.2,
    callbacks=[early_stop, checkpoint]
)

loss, accuracy = model.evaluate(X_test, y_test)

print(f"\nGRU Test Accuracy: {accuracy:.4f}")