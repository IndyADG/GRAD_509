import matplotlib.pyplot as plt
import pandas as pd

# evaluate model on unseen test data
def evaluate_model(model, test_images, test_labels):
    test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f} \nTest Loss: {test_loss:.4f}")

# plot training and validation history
def plot_history(history, title="Training and Validation History"):
    metrics = ["loss", "accuracy", "val_loss", "val_accuracy"]
    #df = pd.DataFrame({k: history.history[k] for k in metrics if k in history.history})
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

