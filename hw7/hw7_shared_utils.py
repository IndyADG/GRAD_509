import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

# evaluate model on unseen test data
def evaluate_model(model, test_images, test_labels):
    model.summary()
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f} \nTest Loss: {test_loss:.4f}")

# plot training and validation history
def plot_history(history, title="Training and Validation History"):
    plt.clf()
    metrics = ["loss", "accuracy", "val_loss", "val_accuracy"]
    df = pd.DataFrame(history.history)
    df.index = df.index + 1

    df.plot(
        figsize=(8, 5),
        style=["r--", "r--.", "b-", "b-*"],
        grid=True,
        xlabel="Epoch",
        xticks=df.index,
        title=title,
    )
    plt.show()


def confusion_mtrx_display(test_labels, predict_labels, title, display_labels=None):
    ConfusionMatrixDisplay.from_predictions(
        test_labels,
        predict_labels,
        display_labels=display_labels,
        cmap="Blues"
    )
    plt.title(title)
    plt.show()

