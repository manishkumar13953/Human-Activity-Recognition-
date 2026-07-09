from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout


def build_lstm_model(input_shape, num_classes):

    model = Sequential()

    model.add(
        LSTM(
            units=64,
            input_shape=input_shape,
            return_sequences=True
        )
    )

    model.add(Dropout(0.5))

    model.add(
        LSTM(
            units=32
        )
    )

    model.add(Dropout(0.5))

    model.add(
        Dense(
            units=32,
            activation="relu"
        )
    )

    model.add(
        Dense(
            units=num_classes,
            activation="softmax"
        )
    )

    return model