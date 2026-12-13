### GRAD509 Hw 7 Problem 1 ###
# Complete a handwritten digit recognition task for MNIST dataset (i.e. multi-class classification task with
# 10 classes), using a fully-connected neural network (FCNN).

import tensorflow as tf
from tensorflow.keras import datasets

(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()
tf.random.set_seed(42)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=[28, 28]),
    tf.keras.layers.Rescaling(1.0/255), # scaling pixel values to range [0, 1] from [0, 255]
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(300, activation='relu'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Adam optimizer still performed a bit better and converged more quickly than SGD after rescaling was applied,
# but loss was slightly higher than SGD as well
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history = model.fit(train_images, train_labels, epochs=12, validation_split=0.2)

# evaluate on unseen test data
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f} \nTest Loss: {test_loss:.4f}")

# plot training and validation history
import matplotlib.pyplot as plt
import pandas as pd

pd.DataFrame(history.history).plot(
    figsize=(8, 5), style=['r--', 'r--.', 'b-', 'b-*'], grid=True, xlabel="Epoch")
plt.show()
