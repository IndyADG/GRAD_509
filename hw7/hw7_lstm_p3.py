### GRAD509 Hw 7 Problem 3 ###
# The IMDB dataset is a set of 50,000 highly polarized reviews from the Internet Movie
# Database. In this problem, your task is to develop an LSTM-based recurrent neural network model
# to automatically identify whether a given review is positive or negative.

import tensorflow as tf
from tensorflow.keras import datasets

from hw7.hw7_shared_utils import plot_history, evaluate_model, confusion_mtrx_display

max_review_length = 350
vocab_count_limit = 15000

(x_train, y_train), (x_test, y_test) = datasets.imdb.load_data(num_words=vocab_count_limit)

# reshape varying review lengths to uniform 2D arrays
x_train = tf.keras.utils.pad_sequences(x_train, maxlen=max_review_length, padding="pre", truncating="post")
x_test = tf.keras.utils.pad_sequences(x_test, maxlen=max_review_length, padding="pre", truncating="post")
tf.random.set_seed(42)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(max_review_length,)),
    tf.keras.layers.Embedding(input_dim=vocab_count_limit, output_dim=48),
    tf.keras.layers.LSTM(128, dropout=0.3),
    # each layer's dropout regularization makes a random subset of neurons output zero & limits overfitting
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(x_train, y_train, epochs=5, validation_split=0.2)

plot_history(history)
evaluate_model(model, x_test, y_test)

# Convert predicted probabilities to binary predictions for confusion matrix display
predictions = model.predict(x_test, batch_size=256, verbose=0).flatten()
pos_preds = (predictions >= 0.5).astype(int)

confusion_mtrx_display(
    y_test,
    pos_preds,
    title="Problem 3: IMDB LSTM Confusion Matrix",
    display_labels=["Negative", "Positive"]
)

