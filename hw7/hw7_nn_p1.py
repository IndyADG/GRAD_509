### GRAD509 Hw 7 Problem 1 ###
# Complete a handwritten digit recognition task for MNIST dataset (i.e. multi-class classification task with
# 10 classes), using a fully-connected neural network (FCNN).

import tensorflow as tf
from tensorflow.keras import datasets, layers, callbacks
from hw7_shared_utils import evaluate_model, plot_history, confusion_mtrx_display

(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()
tf.random.set_seed(42)

model = tf.keras.Sequential([
    layers.Input(shape=[28, 28]),
    layers.Rescaling(1.0/255), # scaling pixel values to range [0, 1] from [0, 255]
    layers.Flatten(),
    layers.Dense(300, activation='relu'),
    # each dropout regularization makes a random subset of neurons output zero & limits overfitting
    layers.Dropout(0.2),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(10, activation='softmax')
])

# Adam optimizer performs similarly to SGD w/ rescaling applied but converges much more quickly
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Stop training when validation loss doesn't meaningfully improve for specified # of epochs
early_stop = callbacks.EarlyStopping(
    monitor="val_loss", min_delta=1e-4,
    patience=4, restore_best_weights=True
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
confusion_mtrx_display(test_labels, predict_labels, "MNIST FCNN Confusion Matrix", range(10))

