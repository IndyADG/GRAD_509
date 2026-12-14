### GRAD509 Hw 7 Problem 2 ###
# Focus on the same handwritten digit recognition task for MNIST dataset. In this project, you are asked to design a
# convolutional neural network (CNN) with two convolutional layers and two max-pooling layers.

import tensorflow as tf
from sklearn.metrics import confusion_matrix
from tensorflow.keras import datasets, layers, callbacks
from functools import partial
from hw7_shared_utils import evaluate_model, plot_history, confusion_mtrx_display

(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()
tf.random.set_seed(42)

# Inspired by Geron's HOML w/ Keras & Tensorflow 3rd ed, pg. 496
DefaultConv2D = partial(tf.keras.layers.Conv2D, kernel_size=3, padding="same", activation="relu")
model = tf.keras.Sequential([
    layers.Input(shape=[28, 28]),
    layers.Rescaling(1.0/255), # scaling pixel values to range [0, 1] from [0, 255]
    layers.Reshape((28, 28, 1)), # corrects ndim error related to missing channel dimension in MNIST dataset
    DefaultConv2D(filters=32),
    layers.MaxPooling2D(),
    DefaultConv2D(filters=64),
    layers.MaxPooling2D(),
    layers.Flatten(),
    # each dropout regularization makes a random subset of neurons output zero & limits overfitting
    layers.Dropout(0.2),
    layers.Dense(10, activation="softmax")
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Stop training when validation loss doesn't meaningfully improve for specified # of epochs
early_stop = callbacks.EarlyStopping(
    monitor="val_loss", min_delta=1e-4,
    patience=3, restore_best_weights=True
)

history = model.fit(
    train_images, train_labels,
    epochs=20, callbacks=[early_stop],
    validation_split=0.1
)

plot_history(history)
evaluate_model(model, test_images, test_labels)

# Convert predicted class probabilities into discrete digit labels 0-9 for confusion matrix
predict_labels = tf.argmax(model.predict(test_images, verbose=0), axis=1)
confusion_mtrx_display(test_labels, predict_labels, "MNIST CNN Confusion Matrix")



