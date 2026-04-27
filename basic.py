import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.datasets import make_regression
# df = pd.read_csv("data/Salary_dataset.csv")
# X = df["YearsExperience"].values
# Y = df["Salary"].values
X, Y = make_regression(n_samples=100, n_features=1, noise=15.0, random_state=42)
X = X.flatten()

X = (X - X.mean()) / X.std()

def predict(w,b,x):
    return w*x + b

def compute_gradients(w, b, X, Y):
    n = len(X)

    dw = 0
    db = 0

    for x, y in zip(X, Y):
        error = (w * x + b) - y
        dw += 2 * x * error
        db += 2 * error

    dw /= n
    db /= n

    return dw, db


w = 0.0
b = 0.0
lr = 0.01  # works well because we normalized X

epochs = 1000

loss_history = []

for epoch in range(epochs):

    dw, db = compute_gradients(w, b, X, Y)

    w = w - lr * dw
    b = b - lr * db

    # compute loss for monitoring
    loss = np.mean((w * X + b - Y) ** 2)
    loss_history.append(loss)

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: w={w:.4f}, b={b:.4f}, loss={loss:.2f}")

# -----------------------------
# 6. Predictions (Vanilla GD)
# -----------------------------
predictions_vanilla = w * X + b

# -----------------------------
# 7. SGD Implementation
# -----------------------------
print("\n--- Starting SGD ---")
w_sgd = 0.0
b_sgd = 0.0
lr_sgd = 0.01

epochs_sgd = 50 # SGD converges faster per epoch since it updates n times per epoch

loss_history_sgd = []

for epoch in range(epochs_sgd):
    # Shuffle data for SGD
    indices = np.random.permutation(len(X))
    
    for i in indices:
        x_i = X[i]
        y_i = Y[i]
        
        # Calculate gradients for a single data point
        error = (w_sgd * x_i + b_sgd) - y_i
        dw_sgd = 2 * x_i * error
        db_sgd = 2 * error
        
        # Update weights immediately
        w_sgd = w_sgd - lr_sgd * dw_sgd
        b_sgd = b_sgd - lr_sgd * db_sgd
        
    # Compute loss over all data after full pass
    loss_sgd = np.mean((w_sgd * X + b_sgd - Y) ** 2)
    loss_history_sgd.append(loss_sgd)

    if epoch % 10 == 0:
        print(f"SGD Epoch {epoch}: w={w_sgd:.4f}, b={b_sgd:.4f}, loss={loss_sgd:.2f}")

predictions_sgd = w_sgd * X + b_sgd

# -----------------------------
# 8. Minibatch GD Implementation
# -----------------------------
print("\n--- Starting Minibatch GD ---")
w_mb = 0.0
b_mb = 0.0
lr_mb = 0.01
batch_size = 4  # Small batch size since dataset is small
epochs_mb = 200 # Number of epochs between Vanilla and SGD

loss_history_mb = []

for epoch in range(epochs_mb):
    # Shuffle data for Minibatch
    indices = np.random.permutation(len(X))
    X_shuffled = X[indices]
    Y_shuffled = Y[indices]
    
    for i in range(0, len(X), batch_size):
        X_batch = X_shuffled[i:i+batch_size]
        Y_batch = Y_shuffled[i:i+batch_size]
        
        # Calculate gradients for the batch
        error = (w_mb * X_batch + b_mb) - Y_batch
        dw_mb = np.mean(2 * X_batch * error)
        db_mb = np.mean(2 * error)
        
        # Update weights
        w_mb = w_mb - lr_mb * dw_mb
        b_mb = b_mb - lr_mb * db_mb
        
    # Compute loss over all data after full pass
    loss_mb = np.mean((w_mb * X + b_mb - Y) ** 2)
    loss_history_mb.append(loss_mb)

    if epoch % 40 == 0:
        print(f"Minibatch Epoch {epoch}: w={w_mb:.4f}, b={b_mb:.4f}, loss={loss_mb:.2f}")

predictions_mb = w_mb * X + b_mb

# -----------------------------
# 9. Plot results
# -----------------------------
plt.figure(figsize=(10, 5))

# data points
plt.scatter(X, Y, label="Data")

# fitted lines
plt.plot(X, predictions_vanilla, color="red", label="Vanilla GD Model")
plt.plot(X, predictions_sgd, color="green", linestyle="dashed", label="SGD Model")
plt.plot(X, predictions_mb, color="orange", linestyle="dotted", linewidth=2, label="Minibatch GD Model")

plt.legend()
plt.title("Linear Regression: GD Variants Comparison")
plt.show()

# -----------------------------
# 10. Loss curve
# -----------------------------
plt.figure(figsize=(10, 5))
plt.plot(loss_history, label="Vanilla GD Loss (1000 epochs)")
plt.plot(loss_history_sgd, label="SGD Loss (50 epochs)", color="green")
plt.plot(loss_history_mb, label="Minibatch GD Loss (200 epochs)", color="orange")
plt.title("Loss over time")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.legend()
plt.show()

# -----------------------------
# 11. Test prediction
# -----------------------------
# test_x = (5 - df["YearsExperience"].mean()) / df["YearsExperience"].std()
test_x = 0.5  # Dummy standardized value for testing
print("\nPrediction for 5 years experience:")
print(f"Vanilla GD:   {w * test_x + b:.2f}")
print(f"SGD:          {w_sgd * test_x + b_sgd:.2f}")
print(f"Minibatch GD: {w_mb * test_x + b_mb:.2f}")