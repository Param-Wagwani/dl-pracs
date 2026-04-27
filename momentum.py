import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# 1. Load and prepare data
# -----------------------------
from sklearn.datasets import make_regression
# df = pd.read_csv("data/Salary_dataset.csv")
# X = df["YearsExperience"].values
# Y = df["Salary"].values
X, Y = make_regression(n_samples=100, n_features=1, noise=15.0, random_state=42)
X = X.flatten()

# Normalize X
X = (X - X.mean()) / X.std()

def compute_gradients(w, b, X, Y):
    n = len(X)
    error = (w * X + b) - Y
    grad_w = np.mean(2 * X * error)
    grad_b = np.mean(2 * error)
    return grad_w, grad_b

# ==========================================
# Common Hyperparameters
# ==========================================
eta = 0.01  # learning rate
gamma = 0.9 # momentum coefficient

# ==========================================
# 2. Vanilla Gradient Descent with Momentum
# ==========================================
print("--- Starting Vanilla GD with Momentum ---")
w_vanilla = 0.0
b_vanilla = 0.0
update_w_vanilla = 0.0
update_b_vanilla = 0.0

epochs_vanilla = 1000
loss_history_vanilla = []

for epoch in range(epochs_vanilla):
    grad_w, grad_b = compute_gradients(w_vanilla, b_vanilla, X, Y)
    
    # Momentum updates: update_t = gamma * update_{t-1} + eta * grad_w_t
    update_w_vanilla = gamma * update_w_vanilla + eta * grad_w
    update_b_vanilla = gamma * update_b_vanilla + eta * grad_b
    
    # Apply updates: w_{t+1} = w_t - update_t
    w_vanilla = w_vanilla - update_w_vanilla
    b_vanilla = b_vanilla - update_b_vanilla
    
    loss = np.mean((w_vanilla * X + b_vanilla - Y) ** 2)
    loss_history_vanilla.append(loss)
    
    if epoch % 100 == 0:
        print(f"Vanilla Momentum Epoch {epoch}: w={w_vanilla:.4f}, b={b_vanilla:.4f}, loss={loss:.2f}")

predictions_vanilla = w_vanilla * X + b_vanilla

# ==========================================
# 3. SGD with Momentum
# ==========================================
print("\n--- Starting SGD with Momentum ---")
w_sgd = 0.0
b_sgd = 0.0
update_w_sgd = 0.0
update_b_sgd = 0.0

epochs_sgd = 50
loss_history_sgd = []

for epoch in range(epochs_sgd):
    indices = np.random.permutation(len(X))
    
    for i in indices:
        x_i = X[i]
        y_i = Y[i]
        
        # Gradients for a single point
        error = (w_sgd * x_i + b_sgd) - y_i
        grad_w = 2 * x_i * error
        grad_b = 2 * error
        
        # Momentum updates
        update_w_sgd = gamma * update_w_sgd + eta * grad_w
        update_b_sgd = gamma * update_b_sgd + eta * grad_b
        
        # Apply updates
        w_sgd = w_sgd - update_w_sgd
        b_sgd = b_sgd - update_b_sgd
        
    # Calculate loss after each epoch pass
    loss = np.mean((w_sgd * X + b_sgd - Y) ** 2)
    loss_history_sgd.append(loss)
    
    if epoch % 10 == 0:
        print(f"SGD Momentum Epoch {epoch}: w={w_sgd:.4f}, b={b_sgd:.4f}, loss={loss:.2f}")

predictions_sgd = w_sgd * X + b_sgd

# ==========================================
# 4. Minibatch GD with Momentum
# ==========================================
print("\n--- Starting Minibatch GD with Momentum ---")
w_mb = 0.0
b_mb = 0.0
update_w_mb = 0.0
update_b_mb = 0.0

batch_size = 4
epochs_mb = 200
loss_history_mb = []

for epoch in range(epochs_mb):
    indices = np.random.permutation(len(X))
    X_shuffled = X[indices]
    Y_shuffled = Y[indices]
    
    for i in range(0, len(X), batch_size):
        X_batch = X_shuffled[i:i+batch_size]
        Y_batch = Y_shuffled[i:i+batch_size]
        
        # Gradients for the batch
        error = (w_mb * X_batch + b_mb) - Y_batch
        grad_w = np.mean(2 * X_batch * error)
        grad_b = np.mean(2 * error)
        
        # Momentum updates
        update_w_mb = gamma * update_w_mb + eta * grad_w
        update_b_mb = gamma * update_b_mb + eta * grad_b
        
        # Apply updates
        w_mb = w_mb - update_w_mb
        b_mb = b_mb - update_b_mb
        
    # Calculate loss after each epoch pass
    loss = np.mean((w_mb * X + b_mb - Y) ** 2)
    loss_history_mb.append(loss)
    
    if epoch % 40 == 0:
        print(f"Minibatch Momentum Epoch {epoch}: w={w_mb:.4f}, b={b_mb:.4f}, loss={loss:.2f}")

predictions_mb = w_mb * X + b_mb

# ==========================================
# 5. Plotting Results
# ==========================================
plt.figure(figsize=(10, 5))
plt.scatter(X, Y, label="Data")
plt.plot(X, predictions_vanilla, color="red", label="Vanilla Momentum")
plt.plot(X, predictions_sgd, color="green", linestyle="dashed", label="SGD Momentum")
plt.plot(X, predictions_mb, color="orange", linestyle="dotted", linewidth=2, label="Minibatch Momentum")
plt.legend()
plt.title("Linear Regression: Momentum Variants Comparison")
plt.show()

# Loss Curve
plt.figure(figsize=(10, 5))
plt.plot(loss_history_vanilla, label="Vanilla Momentum (1000 epochs)", color="red")
plt.plot(loss_history_sgd, label="SGD Momentum (50 epochs)", color="green")
plt.plot(loss_history_mb, label="Minibatch Momentum (200 epochs)", color="orange")
plt.title("Loss over time with Momentum")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.legend()
plt.show()

# ==========================================
# 6. Test prediction
# ==========================================
# test_x = (5 - df["YearsExperience"].mean()) / df["YearsExperience"].std()
test_x = 0.5  # Dummy standardized value for testing
print("\nPrediction for 5 years experience:")
print(f"Vanilla Momentum:   {w_vanilla * test_x + b_vanilla:.2f}")
print(f"SGD Momentum:       {w_sgd * test_x + b_sgd:.2f}")
print(f"Minibatch Momentum: {w_mb * test_x + b_mb:.2f}")
