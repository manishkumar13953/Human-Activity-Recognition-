from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout

def build_gru_model(input_shape, num_classes):

    model = Sequential()

    model.add(
        GRU(
            64,
            input_shape=input_shape,
            return_sequences=False
        )
    )

    model.add(Dropout(0.5))

    model.add(Dense(64, activation="relu"))

    model.add(Dense(num_classes, activation="softmax"))

    return model