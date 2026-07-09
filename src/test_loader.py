from data_loader import load_dataset

X_train, X_test, y_train, y_test = load_dataset()

print("Training Data :", X_train.shape)
print("Testing Data  :", X_test.shape)

print("Training Labels :", y_train.shape)
print("Testing Labels  :", y_test.shape)

print("\nFirst 10 Labels:")
print(y_train[:10])