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
    error = (w * X + b) - Y
    grad_w = np.mean(2 * X * error)
    grad_b = np.mean(2 * error)
    return grad_w, grad_b

# ==========================================
# Common Hyperparameters
# ==========================================
eta = 100.0  # learning rate (higher to account for unnormalized Y)
beta1 = 0.9  # momentum
beta2 = 0.999 # variance scaling
epsilon = 1e-8 # tiny value

# ==========================================
# 2. Vanilla Adam
# ==========================================
print("--- Starting Vanilla Adam ---")
w_vanilla = 0.0
b_vanilla = 0.0
m_w_vanilla = 0.0
m_b_vanilla = 0.0
v_w_vanilla = 0.0
v_b_vanilla = 0.0

epochs_vanilla = 1000
loss_history_vanilla = []
t_vanilla = 1  # Time step

for epoch in range(epochs_vanilla):
    grad_w, grad_b = compute_gradients(w_vanilla, b_vanilla, X, Y)
    
    # Step 1: Estimate the Moments
    m_w_vanilla = beta1 * m_w_vanilla + (1 - beta1) * grad_w
    m_b_vanilla = beta1 * m_b_vanilla + (1 - beta1) * grad_b
    
    v_w_vanilla = beta2 * v_w_vanilla + (1 - beta2) * (grad_w**2)
    v_b_vanilla = beta2 * v_b_vanilla + (1 - beta2) * (grad_b**2)
    
    # Step 2: Bias Correction
    m_w_hat = m_w_vanilla / (1 - beta1**t_vanilla)
    m_b_hat = m_b_vanilla / (1 - beta1**t_vanilla)
    
    v_w_hat = v_w_vanilla / (1 - beta2**t_vanilla)
    v_b_hat = v_b_vanilla / (1 - beta2**t_vanilla)
    
    # Step 3: Final Weight Update
    w_vanilla -= (eta / (np.sqrt(v_w_hat) + epsilon)) * m_w_hat
    b_vanilla -= (eta / (np.sqrt(v_b_hat) + epsilon)) * m_b_hat
    
    loss = np.mean((w_vanilla * X + b_vanilla - Y) ** 2)
    loss_history_vanilla.append(loss)
    
    if epoch % 100 == 0:
        print(f"Vanilla Adam Epoch {epoch}: w={w_vanilla:.4f}, b={b_vanilla:.4f}, loss={loss:.2f}")
        
    t_vanilla += 1

predictions_vanilla = w_vanilla * X + b_vanilla

# ==========================================
# 3. SGD with Adam
# ==========================================
print("\n--- Starting SGD with Adam ---")
w_sgd = 0.0
b_sgd = 0.0
m_w_sgd = 0.0
m_b_sgd = 0.0
v_w_sgd = 0.0
v_b_sgd = 0.0

epochs_sgd = 50
loss_history_sgd = []
t_sgd = 1

for epoch in range(epochs_sgd):
    indices = np.random.permutation(len(X))
    
    for i in indices:
        x_i = X[i]
        y_i = Y[i]
        
        # Calculate gradients for a SINGLE data point
        error = (w_sgd * x_i + b_sgd) - y_i
        grad_w = 2 * x_i * error
        grad_b = 2 * error
        
        # Step 1: Estimate the Moments
        m_w_sgd = beta1 * m_w_sgd + (1 - beta1) * grad_w
        m_b_sgd = beta1 * m_b_sgd + (1 - beta1) * grad_b
        
        v_w_sgd = beta2 * v_w_sgd + (1 - beta2) * (grad_w**2)
        v_b_sgd = beta2 * v_b_sgd + (1 - beta2) * (grad_b**2)
        
        # Step 2: Bias Correction
        m_w_hat = m_w_sgd / (1 - beta1**t_sgd)
        m_b_hat = m_b_sgd / (1 - beta1**t_sgd)
        
        v_w_hat = v_w_sgd / (1 - beta2**t_sgd)
        v_b_hat = v_b_sgd / (1 - beta2**t_sgd)
        
        # Step 3: Final Weight Update
        w_sgd -= (eta / (np.sqrt(v_w_hat) + epsilon)) * m_w_hat
        b_sgd -= (eta / (np.sqrt(v_b_hat) + epsilon)) * m_b_hat
        
        t_sgd += 1
        
    loss = np.mean((w_sgd * X + b_sgd - Y) ** 2)
    loss_history_sgd.append(loss)
    
    if epoch % 10 == 0:
        print(f"SGD Adam Epoch {epoch}: w={w_sgd:.4f}, b={b_sgd:.4f}, loss={loss:.2f}")

predictions_sgd = w_sgd * X + b_sgd

# ==========================================
# 4. Minibatch GD with Adam
# ==========================================
print("\n--- Starting Minibatch GD with Adam ---")
w_mb = 0.0
b_mb = 0.0
m_w_mb = 0.0
m_b_mb = 0.0
v_w_mb = 0.0
v_b_mb = 0.0

batch_size = 4
epochs_mb = 200
loss_history_mb = []
t_mb = 1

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
        
        # Step 1: Estimate the Moments
        m_w_mb = beta1 * m_w_mb + (1 - beta1) * grad_w
        m_b_mb = beta1 * m_b_mb + (1 - beta1) * grad_b
        
        v_w_mb = beta2 * v_w_mb + (1 - beta2) * (grad_w**2)
        v_b_mb = beta2 * v_b_mb + (1 - beta2) * (grad_b**2)
        
        # Step 2: Bias Correction
        m_w_hat = m_w_mb / (1 - beta1**t_mb)
        m_b_hat = m_b_mb / (1 - beta1**t_mb)
        
        v_w_hat = v_w_mb / (1 - beta2**t_mb)
        v_b_hat = v_b_mb / (1 - beta2**t_mb)
        
        # Step 3: Final Weight Update
        w_mb -= (eta / (np.sqrt(v_w_hat) + epsilon)) * m_w_hat
        b_mb -= (eta / (np.sqrt(v_b_hat) + epsilon)) * m_b_hat
        
        t_mb += 1
        
    loss = np.mean((w_mb * X + b_mb - Y) ** 2)
    loss_history_mb.append(loss)
    
    if epoch % 40 == 0:
        print(f"Minibatch Adam Epoch {epoch}: w={w_mb:.4f}, b={b_mb:.4f}, loss={loss:.2f}")

predictions_mb = w_mb * X + b_mb

# ==========================================
# 5. Plotting Results
# ==========================================
plt.figure(figsize=(10, 5))
plt.scatter(X, Y, label="Data")
plt.plot(X, predictions_vanilla, color="red", label="Vanilla Adam")
plt.plot(X, predictions_sgd, color="green", linestyle="dashed", label="SGD Adam")
plt.plot(X, predictions_mb, color="orange", linestyle="dotted", linewidth=2, label="Minibatch Adam")
plt.legend()
plt.title("Linear Regression: Adam Variants Comparison")
plt.show()

# Loss Curve
plt.figure(figsize=(10, 5))
plt.plot(loss_history_vanilla, label="Vanilla Adam (1000 epochs)", color="red")
plt.plot(loss_history_sgd, label="SGD Adam (50 epochs)", color="green")
plt.plot(loss_history_mb, label="Minibatch Adam (200 epochs)", color="orange")
plt.title("Loss over time with Adam")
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
print(f"Vanilla Adam:   {w_vanilla * test_x + b_vanilla:.2f}")
print(f"SGD Adam:       {w_sgd * test_x + b_sgd:.2f}")
print(f"Minibatch Adam: {w_mb * test_x + b_mb:.2f}")
