import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# ---------------------------------------------------------
# 1. Load Data
# ---------------------------------------------------------
iris = load_iris()
# The Iris dataset is ordered: 50 Setosa (0), 50 Versicolor (1), 50 Virginica (2).
# We can just grab the first 100 rows to get only Setosa and Versicolor!
# We also only grab the first 2 features to keep it simple for plotting.
X = iris.data[:100, :2] 
y = iris.target[:100]

# ---------------------------------------------------------
# 2. Ultra-Simple Perceptron Algorithm
# ---------------------------------------------------------
learning_rate = 0.01
epochs = 100
weights = np.zeros(2) # 2 weights for our 2 features
bias = 0

# Training loop
for _ in range(epochs):
    for i in range(len(X)):
        # Calculate output
        linear_output = np.dot(X[i], weights) + bias
        y_pred = 1 if linear_output >= 0 else 0
        
        # Update weights and bias
        update = learning_rate * (y[i] - y_pred)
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

# Calculate and draw the decision line
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min = -(weights[0] * x_min + bias) / weights[1]
y_max = -(weights[0] * x_max + bias) / weights[1]

plt.plot([x_min, x_max], [y_min, y_max], color='black', label='Decision Boundary', linewidth=2)

plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')
plt.title('Simple Perceptron')
plt.legend()
plt.show()
