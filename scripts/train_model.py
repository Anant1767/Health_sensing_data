import pandas as pd
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
import ast

from models.cnn_model import CNN1D
from models.conv_lstm_model import ConvLSTM

import torch.nn as nn
import torch.optim as optim


# ----------------------
# LOAD DATA
# ----------------------

df = pd.read_csv("dataset/breathing_dataset_fixed.csv")
print(df["label"].unique())
# convert string lists to python lists
df["flow_window"] = df["flow_window"].apply(ast.literal_eval)
df["thorax_window"] = df["thorax_window"].apply(ast.literal_eval)
df["spo2_window"] = df["spo2_window"].apply(ast.literal_eval)


# combine signals
def combine_signals(row):

    flow = np.array(row["flow_window"])
    thorax = np.array(row["thorax_window"])
    spo2 = np.array(row["spo2_window"])

    signal = np.vstack([flow, thorax, spo2])

    return signal


X = np.array(df.apply(combine_signals, axis=1).tolist())
y = df["label"].values
groups = df["participant"].values


# ----------------------
# LOPO CROSS VALIDATION
# ----------------------

logo = LeaveOneGroupOut()

accuracies = []
precisions = []
recalls = []

for train_idx, test_idx in logo.split(X, y, groups):

    X_train = torch.tensor(X[train_idx], dtype=torch.float32)
    X_test = torch.tensor(X[test_idx], dtype=torch.float32)

    y_train = torch.tensor(y[train_idx], dtype=torch.long)
    y_test = torch.tensor(y[test_idx], dtype=torch.long)

    model = CNN1D()

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # ----------------------
    # TRAIN
    # ----------------------

    for epoch in range(10):

        model.train()

        outputs = model(X_train)
        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # ----------------------
    # TEST
    # ----------------------

    model.eval()

    with torch.no_grad():

        outputs = model(X_test)

        preds = torch.argmax(outputs, axis=1).numpy()

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)

    cm = confusion_matrix(y_test, preds)

    print("\nFold Results")
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("Confusion Matrix:\n", cm)

    accuracies.append(acc)
    precisions.append(prec)
    recalls.append(rec)


print("\nFinal Results")

print("Average Accuracy:", np.mean(accuracies))
print("Average Precision:", np.mean(precisions))
print("Average Recall:", np.mean(recalls))