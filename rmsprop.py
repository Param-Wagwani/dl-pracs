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
    """
    error = (w * X + b) - Y
    grad_w = np.mean(2 * X * error)
    grad_b = np.mean(2 * error)
    return grad_w, grad_b

# ==========================================
# Common Hyperparameters
# ==========================================
# With RMSProp, the learning rate doesn't decay as extremely as Adagrad
# because v_t is an exponentially weighted moving average. 
# However, unnormalized target Y still means we need a reasonably large learning rate
# compared to the original 0.01.
eta = 100.0
beta = 0.9  # Decay rate
epsilon = 1e-8 # small constant to avoid division by zero

# ==========================================
# 2. Vanilla RMSProp
# ==========================================
print("--- Starting Vanilla RMSProp ---")
w_vanilla = 0.0
b_vanilla = 0.0
v_w_vanilla = 0.0
v_b_vanilla = 0.0

epochs_vanilla = 1000
loss_history_vanilla = []

for epoch in range(epochs_vanilla):
    grad_w, grad_b = compute_gradients(w_vanilla, b_vanilla, X, Y)
    
    # Step 1: Update the Gradient History (v_t)
    v_w_vanilla = beta * v_w_vanilla + (1 - beta) * (grad_w**2)
    v_b_vanilla = beta * v_b_vanilla + (1 - beta) * (grad_b**2)
    
    # Step 2: Weight Update
    w_vanilla -= (eta / (np.sqrt(v_w_vanilla + epsilon))) * grad_w
    b_vanilla -= (eta / (np.sqrt(v_b_vanilla + epsilon))) * grad_b
    
    loss = np.mean((w_vanilla * X + b_vanilla - Y) ** 2)
    loss_history_vanilla.append(loss)
    
    if epoch % 100 == 0:
        print(f"Vanilla RMSProp Epoch {epoch}: w={w_vanilla:.4f}, b={b_vanilla:.4f}, loss={loss:.2f}")

predictions_vanilla = w_vanilla * X + b_vanilla

# ==========================================
# 3. SGD with RMSProp
# ==========================================
print("\n--- Starting SGD with RMSProp ---")
w_sgd = 0.0
b_sgd = 0.0
v_w_sgd = 0.0
v_b_sgd = 0.0

epochs_sgd = 50
loss_history_sgd = []

for epoch in range(epochs_sgd):
    indices = np.random.permutation(len(X))
    
    for i in indices:
        x_i = X[i]
        y_i = Y[i]
        
        # Calculate gradients for a SINGLE data point
        error = (w_sgd * x_i + b_sgd) - y_i
        grad_w = 2 * x_i * error
        grad_b = 2 * error
        
        # Step 1: Update the Gradient History (v_t)
        v_w_sgd = beta * v_w_sgd + (1 - beta) * (grad_w**2)
        v_b_sgd = beta * v_b_sgd + (1 - beta) * (grad_b**2)
        
        # Step 2: Weight Update
        w_sgd -= (eta / (np.sqrt(v_w_sgd + epsilon))) * grad_w
        b_sgd -= (eta / (np.sqrt(v_b_sgd + epsilon))) * grad_b
        
    loss = np.mean((w_sgd * X + b_sgd - Y) ** 2)
    loss_history_sgd.append(loss)
    
    if epoch % 10 == 0:
        print(f"SGD RMSProp Epoch {epoch}: w={w_sgd:.4f}, b={b_sgd:.4f}, loss={loss:.2f}")

predictions_sgd = w_sgd * X + b_sgd

# ==========================================
# 4. Minibatch GD with RMSProp
# ==========================================
print("\n--- Starting Minibatch GD with RMSProp ---")
w_mb = 0.0
b_mb = 0.0
v_w_mb = 0.0
v_b_mb = 0.0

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
        
        # Calculate gradients for the BATCH
        error = (w_mb * X_batch + b_mb) - Y_batch
        grad_w = np.mean(2 * X_batch * error)
        grad_b = np.mean(2 * error)
        
        # Step 1: Update the Gradient History (v_t)
        v_w_mb = beta * v_w_mb + (1 - beta) * (grad_w**2)
        v_b_mb = beta * v_b_mb + (1 - beta) * (grad_b**2)
        
        # Step 2: Weight Update
        w_mb -= (eta / (np.sqrt(v_w_mb + epsilon))) * grad_w
        b_mb -= (eta / (np.sqrt(v_b_mb + epsilon))) * grad_b
        
    loss = np.mean((w_mb * X + b_mb - Y) ** 2)
    loss_history_mb.append(loss)
    
    if epoch % 40 == 0:
        print(f"Minibatch RMSProp Epoch {epoch}: w={w_mb:.4f}, b={b_mb:.4f}, loss={loss:.2f}")

predictions_mb = w_mb * X + b_mb

# ==========================================
# 5. Plotting Results
# ==========================================
plt.figure(figsize=(10, 5))
plt.scatter(X, Y, label="Data")
plt.plot(X, predictions_vanilla, color="red", label="Vanilla RMSProp")
plt.plot(X, predictions_sgd, color="green", linestyle="dashed", label="SGD RMSProp")
plt.plot(X, predictions_mb, color="orange", linestyle="dotted", linewidth=2, label="Minibatch RMSProp")
plt.legend()
plt.title("Linear Regression: RMSProp Variants Comparison")
plt.show()

# Loss Curve
plt.figure(figsize=(10, 5))
plt.plot(loss_history_vanilla, label="Vanilla RMSProp (1000 epochs)", color="red")
plt.plot(loss_history_sgd, label="SGD RMSProp (50 epochs)", color="green")
plt.plot(loss_history_mb, label="Minibatch RMSProp (200 epochs)", color="orange")
plt.title("Loss over time with RMSProp")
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
print(f"Vanilla RMSProp:   {w_vanilla * test_x + b_vanilla:.2f}")
print(f"SGD RMSProp:       {w_sgd * test_x + b_sgd:.2f}")
print(f"Minibatch RMSProp: {w_mb * test_x + b_mb:.2f}")
