import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, Model
from tensorflow.keras.datasets import fashion_mnist

# Load dataset
(x_train, _), (x_test, _) = fashion_mnist.load_data()

# Normalize
x_train, x_test = x_train / 255.0, x_test / 255.0

# ------------------------
# Define Autoencoder
# ------------------------

class AE(Model):
    def __init__(self):
        super().__init__()

        self.encoder = tf.keras.Sequential([
            layers.Flatten(),
            layers.Dense(64, activation='relu')
        ])

        self.decoder = tf.keras.Sequential([
            layers.Dense(28 * 28, activation='sigmoid'),
            layers.Reshape((28, 28))
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


# Create model
ae = AE()

# Compile
ae.compile(optimizer='adam', loss='mse')

# Train
ae.fit(
    x_train, x_train,
    epochs=10,
    shuffle=True,
    validation_data=(x_test, x_test)
)

# Reconstruct images
decoded = ae(x_test).numpy()

# ------------------------
# Visualization
# ------------------------

plt.figure(figsize=(20, 4))

for i in range(10):
    # Original images
    plt.subplot(2, 10, i + 1)
    plt.imshow(x_test[i], cmap='gray')
    plt.axis('off')
    plt.title("Original")

    # Reconstructed images
    plt.subplot(2, 10, i + 11)
    plt.imshow(decoded[i], cmap='gray')
    plt.axis('off')
    plt.title("Reconstructed")

plt.show()