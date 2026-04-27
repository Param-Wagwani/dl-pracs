import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ---------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------
iris = load_iris()
# Grab the first 100 rows for Setosa (0) and Versicolor (1)
X = iris.data[:100, :2] 
y = iris.target[:100]

# For continuous models using exponents (like Sigmoid), it's highly 
# recommended to scale the data to prevent math overflow errors.
# We'll do a very simple standard scaling:
X = (X - X.mean(axis=0)) / X.std(axis=0)

# ---------------------------------------------------------
# 2. Ultra-Simple Continuous Perceptron Algorithm
# ---------------------------------------------------------
learning_rate = 0.5
epochs = 200
weights = np.zeros(2) 
bias = 0

# The continuous activation function (Sigmoid)
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Training loop
for _ in range(epochs):
    for i in range(len(X)):
        # Calculate continuous output (values between 0 and 1)
        linear_output = np.dot(X[i], weights) + bias
        y_pred = sigmoid(linear_output)
        
        # Derivative of sigmoid: f(x) * (1 - f(x))
        derivative = y_pred * (1 - y_pred)
        
        # Update weights and bias
        # Notice we multiply by the derivative now!
        update = learning_rate * (y[i] - y_pred) * derivative
        weights += update * X[i]
        bias += update

print(f"Final Weights: {weights}")
print(f"Final Bias: {bias}")

# ---------------------------------------------------------
# 3. Simple Plot
# ---------------------------------------------------------
# Plot the points
plt.scatter(X[y == 0][:, 0], X[y == 0][:, 1], color='red', label='Setosa (0)')
plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], color='blue', label='Versicolor (1)')

# The decision boundary is exactly where the Sigmoid output is 0.5.
# Sigmoid(x) = 0.5 when x = 0.
# Therefore, our line equation is exactly the same: w0*x + w1*y + bias = 0
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min = -(weights[0] * x_min + bias) / weights[1]
y_max = -(weights[0] * x_max + bias) / weights[1]

plt.plot([x_min, x_max], [y_min, y_max], color='black', label='Decision Boundary', linewidth=2)

plt.xlabel('Sepal Length (Standardized)')
plt.ylabel('Sepal Width (Standardized)')
plt.title('Simple Continuous Perceptron (Sigmoid)')
plt.legend()
plt.show()
