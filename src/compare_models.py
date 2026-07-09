import time
import os
from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score
import numpy as np

from data_loader import load_dataset

X_train, X_test, y_train, y_test = load_dataset()

models = {
    "LSTM": "models/lstm_har_model.keras",
    "GRU": "models/gru_har_model.keras"
}

print("-"*50)
print("{:<10} {:<15}".format("Model","Accuracy"))
print("-"*50)

for name,path in models.items():

    model = load_model(path)

    start=time.time()

    pred=model.predict(X_test,verbose=0)

    end=time.time()

    pred=np.argmax(pred,axis=1)

    acc=accuracy_score(y_test,pred)

    print("{:<10} {:<15.4f}".format(name,acc))

print("-"*50)