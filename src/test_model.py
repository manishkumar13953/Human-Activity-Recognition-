from model import build_lstm_model

model = build_lstm_model(
    input_shape=(128, 9),
    num_classes=6
)

model.summary()