import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, datasets

# 1. Load and prepare data (Flattened for simplicity)
(x_train, _), (x_test, _) = datasets.mnist.load_data()
x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0

# 2. Build the Simple Autoencoder
model = models.Sequential([
    # Encoder: Compress 784 pixels down to 32
    layers.Dense(128, activation="relu", input_shape=(784,)),
    layers.Dense(32, activation="relu"),

    # Decoder: Reconstruct 32 back up to 784
    layers.Dense(128, activation="relu"),
    layers.Dense(784, activation="sigmoid")
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])

# 3. Train (Input and Target are both 'x_train')
print("Training Autoencoder...")
history = model.fit(x_train, x_train, epochs=10, batch_size=256, validation_data=(x_test, x_test))

# 4. Plot Loss Curves
plt.figure(figsize=(12, 5))

# Plot MSE Loss
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss (MSE)')
plt.plot(history.history['val_loss'], label='Validation Loss (MSE)')
plt.title('Autoencoder Reconstruction Loss')
plt.xlabel('Epochs')
plt.ylabel('MSE')
plt.legend()

# Plot MAE Error
plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='Training MAE', color='orange')
plt.plot(history.history['val_mae'], label='Validation MAE', color='red')
plt.title('Mean Absolute Error')
plt.xlabel('Epochs')
plt.ylabel('MAE')
plt.legend()

plt.tight_layout()
plt.show()

# 5. Test and Visualize Reconstructions
preds = model.predict(x_test)

plt.figure(figsize=(10, 4))
plt.suptitle("Top: Original | Bottom: Autoencoder Reconstruction", fontsize=14)
for i in range(5):
    # Original
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap="gray")
    plt.axis("off")

    # Reconstructed
    plt.subplot(2, 5, i + 6)
    plt.imshow(preds[i].reshape(28, 28), cmap="gray")
    plt.axis("off")
plt.show()