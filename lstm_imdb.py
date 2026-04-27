import tensorflow as tf
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# ---------------------------------------------------------
# 1. Load Data (Requires Internet for the first run)
# ---------------------------------------------------------
vocab_size = 10000  # Only keep the top 10,000 most frequent words
max_length = 200    # Truncate or pad reviews to 200 words

print("Downloading/Loading IMDB Dataset...")
# Note: This will download data from the internet if it's not cached locally.
(x_train, y_train), (x_test, y_test) = datasets.imdb.load_data(num_words=vocab_size)

# Pad sequences to ensure uniform length for the neural network
x_train = pad_sequences(x_train, maxlen=max_length)
x_test = pad_sequences(x_test, maxlen=max_length)

# ---------------------------------------------------------
# 2. Build the LSTM Model
# ---------------------------------------------------------
model = models.Sequential([
    # Embedding layer converts integer word indices into dense vectors
    layers.Embedding(input_dim=vocab_size, output_dim=32, input_length=max_length),
    
    # LSTM layer to capture sequential dependencies in the text (Context)
    layers.LSTM(32),
    
    # Output layer for binary classification (0 = Negative Review, 1 = Positive Review)
    layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# ---------------------------------------------------------
# 3. Train the Model
# ---------------------------------------------------------
print("Training Model...")
# Capture the training history for plotting
history = model.fit(x_train, y_train, epochs=10, batch_size=64, validation_split=0.2)

# ---------------------------------------------------------
# 4. Evaluate
# ---------------------------------------------------------
loss, accuracy = model.evaluate(x_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# ---------------------------------------------------------
# Plotting Loss and Accuracy Curves
# ---------------------------------------------------------
plt.figure(figsize=(12, 5))

# Plot Loss Curve
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

# Plot Accuracy Curve
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Confusion Matrix & Classification Report
# ---------------------------------------------------------
print("\nGenerating predictions for evaluation...")
# Model outputs probabilities between 0 and 1 (Sigmoid).
# We threshold at 0.5 to get binary predictions (0 or 1).
y_pred_probs = model.predict(x_test)
y_pred = (y_pred_probs > 0.5).astype("int32")

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Negative (0)', 'Positive (1)']))

# Confusion Matrix Heatmap
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, 
            xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted Sentiment')
plt.ylabel('True Sentiment')
plt.show()
