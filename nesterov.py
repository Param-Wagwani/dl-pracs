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
    """
    Computes gradients using the provided weights, biases, and data.
    Useful for Vanilla NAG where we compute gradients for the whole dataset.
    """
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
# 2. Vanilla Nesterov Accelerated Gradient (NAG)
# ==========================================
print("--- Starting Vanilla NAG ---")
w_vanilla = 0.0
b_vanilla = 0.0
update_w_vanilla = 0.0
update_b_vanilla = 0.0

epochs_vanilla = 1000
loss_history_vanilla = []

for epoch in range(epochs_vanilla):
    # Step A: Look Ahead
    w_look_ahead = w_vanilla - gamma * update_w_vanilla
    b_look_ahead = b_vanilla - gamma * update_b_vanilla
    
    # Calculate gradients at the "look-ahead" point
    grad_w, grad_b = compute_gradients(w_look_ahead, b_look_ahead, X, Y)
    
    # Step B: Calculate Update
    update_w_vanilla = gamma * update_w_vanilla + eta * grad_w
    update_b_vanilla = gamma * update_b_vanilla + eta * grad_b
    
    # Step C: Final Update
    w_vanilla = w_vanilla - update_w_vanilla
    b_vanilla = b_vanilla - update_b_vanilla
    
    # Calculate loss at the true updated position
    loss = np.mean((w_vanilla * X + b_vanilla - Y) ** 2)
    loss_history_vanilla.append(loss)
    
    if epoch % 100 == 0:
        print(f"Vanilla NAG Epoch {epoch}: w={w_vanilla:.4f}, b={b_vanilla:.4f}, loss={loss:.2f}")

predictions_vanilla = w_vanilla * X + b_vanilla

# ==========================================
# 3. SGD with NAG
# ==========================================
print("\n--- Starting SGD with NAG ---")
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
        
        # Step A: Look Ahead
        w_look_ahead = w_sgd - gamma * update_w_sgd
        b_look_ahead = b_sgd - gamma * update_b_sgd
        
        # Calculate gradients at look-ahead point for a SINGLE data point
        error_look_ahead = (w_look_ahead * x_i + b_look_ahead) - y_i
        grad_w = 2 * x_i * error_look_ahead
        grad_b = 2 * error_look_ahead
        
        # Step B: Calculate Update
        update_w_sgd = gamma * update_w_sgd + eta * grad_w
        update_b_sgd = gamma * update_b_sgd + eta * grad_b
        
        # Step C: Final Update
        w_sgd = w_sgd - update_w_sgd
        b_sgd = b_sgd - update_b_sgd
        
    # Calculate loss after each full epoch
    loss = np.mean((w_sgd * X + b_sgd - Y) ** 2)
    loss_history_sgd.append(loss)
    
    if epoch % 10 == 0:
        print(f"SGD NAG Epoch {epoch}: w={w_sgd:.4f}, b={b_sgd:.4f}, loss={loss:.2f}")

predictions_sgd = w_sgd * X + b_sgd

# ==========================================
# 4. Minibatch GD with NAG
# ==========================================
print("\n--- Starting Minibatch GD with NAG ---")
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
        
        # Step A: Look Ahead
        w_look_ahead = w_mb - gamma * update_w_mb
        b_look_ahead = b_mb - gamma * update_b_mb
        
        # Calculate gradients at look-ahead point for the BATCH
        error_look_ahead = (w_look_ahead * X_batch + b_look_ahead) - Y_batch
        grad_w = np.mean(2 * X_batch * error_look_ahead)
        grad_b = np.mean(2 * error_look_ahead)
        
        # Step B: Calculate Update
        update_w_mb = gamma * update_w_mb + eta * grad_w
        update_b_mb = gamma * update_b_mb + eta * grad_b
        
        # Step C: Final Update
        w_mb = w_mb - update_w_mb
        b_mb = b_mb - update_b_mb
        
    # Calculate loss after each full epoch
    loss = np.mean((w_mb * X + b_mb - Y) ** 2)
    loss_history_mb.append(loss)
    
    if epoch % 40 == 0:
        print(f"Minibatch NAG Epoch {epoch}: w={w_mb:.4f}, b={b_mb:.4f}, loss={loss:.2f}")

predictions_mb = w_mb * X + b_mb

# ==========================================
# 5. Plotting Results
# ==========================================
plt.figure(figsize=(10, 5))
plt.scatter(X, Y, label="Data")
plt.plot(X, predictions_vanilla, color="red", label="Vanilla NAG")
plt.plot(X, predictions_sgd, color="green", linestyle="dashed", label="SGD NAG")
plt.plot(X, predictions_mb, color="orange", linestyle="dotted", linewidth=2, label="Minibatch NAG")
plt.legend()
plt.title("Linear Regression: Nesterov (NAG) Variants Comparison")
plt.show()

# Loss Curve
plt.figure(figsize=(10, 5))
plt.plot(loss_history_vanilla, label="Vanilla NAG (1000 epochs)", color="red")
plt.plot(loss_history_sgd, label="SGD NAG (50 epochs)", color="green")
plt.plot(loss_history_mb, label="Minibatch NAG (200 epochs)", color="orange")
plt.title("Loss over time with NAG")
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
print(f"Vanilla NAG:   {w_vanilla * test_x + b_vanilla:.2f}")
print(f"SGD NAG:       {w_sgd * test_x + b_sgd:.2f}")
print(f"Minibatch NAG: {w_mb * test_x + b_mb:.2f}")
