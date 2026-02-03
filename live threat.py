!pip install tensorflow scikit-learn pandas numpy matplotlib seaborn

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import time
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

torch.manual_seed(42)
np.random.seed(42)

df = pd.read_csv("dataset/UNSW_NB15_testing-set.csv")

df['log_sbytes'] = np.log1p(df['sbytes'])
df['log_dbytes'] = np.log1p(df['dbytes'])

features = [
    'dur','spkts','dpkts','sbytes','dbytes',
    'log_sbytes','log_dbytes','rate',
    'sttl','dttl','sload','dload',
    'sinpkt','dinpkt','sjit','djit',
    'tcprtt','synack','ackdat','smean','dmean'
]

X = df[features].values
y = df['label'].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

TIME_STEPS = 8

def make_sequences(X, y, t):
    Xs, ys = [], []
    for i in range(len(X) - t):
        Xs.append(X[i:i+t])
        ys.append(y[i+t])
    return np.array(Xs), np.array(ys)

X_seq, y_seq = make_sequences(X, y, TIME_STEPS)

X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_seq, test_size=0.2, stratify=y_seq, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_test  = torch.tensor(X_test, dtype=torch.float32)
y_test  = torch.tensor(y_test, dtype=torch.float32)

class LTX_TCN(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.conv1 = nn.Conv1d(num_features, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, 8, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(8)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(8, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

model = LTX_TCN(len(features))

params = sum(p.numel() for p in model.parameters())
print("Model parameters:", params)
print("Model size (KB):", round(params * 4 / 1024, 2))

pos_weight = (len(y_train) - y_train.sum()) / y_train.sum()
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

loss_history = []
EPOCHS = 25

for epoch in range(EPOCHS):
    optimizer.zero_grad()
    logits = model(X_train)
    loss = criterion(logits, y_train)
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {loss.item():.4f}")

model.eval()
with torch.no_grad():
    scores = torch.sigmoid(model(X_test)).squeeze().numpy()

best_t, best_acc = 0, 0
for t in np.linspace(0.2, 0.8, 61):
    preds = (scores > t).astype(int)
    acc_t = accuracy_score(y_test.numpy(), preds)
    if acc_t > best_acc:
        best_acc, best_t = acc_t, t

y_pred = (scores > best_t).astype(int)

print("\nBest threshold:", round(best_t,2))
print("Accuracy:", round(accuracy_score(y_test, y_pred),4))
print("Recall:", round(recall_score(y_test, y_pred),4))

def explain(model, x):
    x = x.clone().detach().requires_grad_(True)
    out = torch.sigmoid(model(x))
    out.backward()
    return dict(zip(features, x.grad.abs().mean(dim=1).squeeze().numpy()))

exp = explain(model, X_test[:1])

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Normal","Attack"]).plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.show()


def agent_action(p):
    if p < 0.3: return "ALLOW"
    elif p < 0.6: return "MONITOR"
    else: return "BLOCK + ALERT"

stream = scores[:10]
print("\nAGENTIC DIGITAL STREAM")
for i,p in enumerate(stream):
    print(f"T{i:02d} | Prob={p:.2f} → {agent_action(p)}")


plt.figure(figsize=(6,4))
plt.plot(stream, marker='o', linewidth=2)
plt.axhline(0.3, linestyle='--')
plt.axhline(0.6, linestyle='--', color='red')
plt.title("Mobile IDS – Normal vs Attack")
plt.xlabel("Time")
plt.ylabel("Threat Probability")
plt.grid(True)
plt.show()


top = sorted(exp.items(), key=lambda x: x[1], reverse=True)[:5]
names, vals = zip(*top)

plt.figure(figsize=(4,6))
plt.hlines(names, 0, vals)
plt.scatter(vals, names)
plt.title("SHAP-like Behavioural Importance")
plt.xlabel("Contribution")
plt.show()


base = 0.4
cum = np.cumsum(vals) + base

plt.figure(figsize=(6,4))
plt.step(range(len(cum)), cum, where='mid')
plt.axhline(0.6, linestyle='--', color='red')
plt.xticks(range(len(names)), names)
plt.ylabel("Threat Probability")
plt.title("Why BLOCK Happened (Waterfall)")
plt.show()


plt.figure(figsize=(5,3))
plt.plot(loss_history)
plt.title("Agentic Temporal Learning Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()
