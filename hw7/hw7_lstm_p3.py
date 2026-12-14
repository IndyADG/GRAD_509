### GRAD509 Hw 7 Problem 3 ###
# The IMDB dataset is a set of 50,000 highly polarized reviews from the Internet Movie
# Database. In this problem, your task is to develop an LSTM-based recurrent neural network model
# to automatically identify whether a given review is positive or negative.

import tensorflow as tf
from tensorflow.keras import datasets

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

# plot training and validation history
import matplotlib.pyplot as plt
import pandas as pd

df = pd.DataFrame(history.history)
# adjust the index to be 1-based for Epoch ticks
df.index = df.index + 1
df.plot(
    figsize=(8, 5), style=['r--', 'r--.', 'b-', 'b-*'],
    grid=True, xlabel="Epoch", xticks=df.index)
plt.show()

# evaluate on unseen test data
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f} \nTest Loss: {test_loss:.4f}")

from sklearn.metrics import classification_report, confusion_matrix

all_probs = model.predict(x_test, batch_size=256, verbose=0).flatten()
all_preds = (all_probs >= 0.5).astype(int)

print("Confusion Matrix:")
print(confusion_matrix(y_test, all_preds))
print("\nClassification Report:")
print(classification_report(y_test, all_preds, target_names=["Negative", "Positive"]))