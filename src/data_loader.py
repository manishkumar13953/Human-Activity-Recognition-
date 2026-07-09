import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "Data", "UCI HAR Dataset")

SIGNAL_FILES = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z"
]

def load_signal(file_path):
    return pd.read_csv(file_path, sep=r"\s+", header=None)

def load_signals(dataset_type):
    signals = []
    for signal in SIGNAL_FILES:
        file_path = os.path.join(
            DATASET_PATH, dataset_type, "Inertial Signals",
            f"{signal}_{dataset_type}.txt"
        )
        signals.append(load_signal(file_path).values)
    return np.stack(signals, axis=-1)

def load_labels(dataset_type):
    file_path = os.path.join(DATASET_PATH, dataset_type, f"y_{dataset_type}.txt")
    return pd.read_csv(file_path, header=None).values.flatten() - 1

def load_dataset():
    X_train = load_signals("train")
    X_test = load_signals("test")
    y_train = load_labels("train")
    y_test = load_labels("test")
    return X_train, X_test, y_train, y_test