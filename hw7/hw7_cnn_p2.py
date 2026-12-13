### GRAD509 Hw 7 Problem 2 ###
# Focus on the same handwritten digit recognition task for MNIST dataset. In this project, you are asked to design a
# convolutional neural network (CNN) with two convolutional layers and two max-pooling layers.

import tensorflow as tf
from tensorflow.keras import datasets
from functools import partial

(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()
tf.random.set_seed(42)

DefaultConv2D = partial(tf.keras.layers.Conv2D, kernel_size=3, padding="same", activation="relu")
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=[28, 28]),
    tf.keras.layers.Rescaling(1.0/255), # scaling pixel values to range [0, 1] from [0, 255]
    tf.keras.layers.Reshape((28, 28, 1)), # corrects ndim error related to missing channel dimension in MNIST dataset
    DefaultConv2D(filters=32),
    tf.keras.layers.MaxPooling2D(),
    DefaultConv2D(filters=64),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    #tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history = model.fit(train_images, train_labels, epochs=8, validation_split=0.2)

# evaluate on unseen test data
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f} \nTest Loss: {test_loss:.4f}")

# plot training and validation history
import matplotlib.pyplot as plt
import pandas as pd

pd.DataFrame(history.history).plot(
    figsize=(8, 5), style=['r--', 'r--.', 'b-', 'b-*'], grid=True, xlabel="Epoch")
plt.show()
