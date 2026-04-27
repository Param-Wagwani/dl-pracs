import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# ---------------------------------------------------------
# 1. Generate Sine Wave Data (NO INTERNET REQUIRED)
# ---------------------------------------------------------
# Generate 1000 data points of a continuous sine wave
x = np.linspace(0, 100, 1000)
y = np.sin(x)

# Create sequences: use the past 50 steps to predict the 51st step
sequence_length = 50
X_data = []
y_data = []

for i in range(len(y) - sequence_length):
    X_data.append(y[i:i + sequence_length])
    y_data.append(y[i + sequence_length])

X_data = np.array(X_data)
y_data = np.array(y_data)

# Reshape for LSTM: [samples, time_steps, features]
# We only have 1 feature (the sine wave value at that time step)
X_data = X_data.reshape((X_data.shape[0], X_data.shape[1], 1))

# Split into train (80%) and test (20%)
split = int(0.8 * len(X_data))
X_train, X_test = X_data[:split], X_data[split:]
y_train, y_test = y_data[:split], y_data[split:]

# ---------------------------------------------------------
# 2. Build the LSTM Model
# ---------------------------------------------------------
model = models.Sequential([
    # LSTM layer to learn the repeating pattern
    layers.LSTM(32, activation='tanh', input_shape=(sequence_length, 1)),
    
    # Dense layer to predict a single continuous value (Regression)
    layers.Dense(1) 
])

# Using Mean Squared Error (MSE) because this is a continuous prediction, not classification
model.compile(optimizer='adam', loss='mse')

# ---------------------------------------------------------
# 3. Train the Model
# ---------------------------------------------------------
print("Training Sine Wave LSTM...")
model.fit(X_train, y_train, epochs=20, batch_size=32, validation_data=(X_test, y_test))

# ---------------------------------------------------------
# 4. Predict and Plot
# ---------------------------------------------------------
print("Generating Predictions...")
predictions = model.predict(X_test)

plt.figure(figsize=(10, 5))
plt.plot(y_test, label="True Sine Wave", color="blue")
plt.plot(predictions, label="LSTM Predictions", color="red", linestyle="--")
plt.title("LSTM Sine Wave Forecasting")
plt.xlabel("Time Steps")
plt.ylabel("Sine Value")
plt.legend()
plt.show()
