import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt

### For comparison only to provided dataset only ###
# Create a Pandas DataFrame from iris data
iris = datasets.load_iris()
irisdf: pd.DataFrame = pd.DataFrame(data=iris.data, columns=iris.feature_names)

# Add the target variable & its target_names value to the DataFrame as Species column
irisdf['species'] = iris.target_names[iris.target]
irisdf_novirg = irisdf[irisdf.species != 'virginica']

means_scikit_iris = irisdf_novirg.iloc[:, :4].mean().to_numpy()
print(means_scikit_iris)
###---------------------------------###

# Read in data and separate X and label y data for sklearn
data = pd.read_csv('sample_data/Model_5_data.csv')
X = data.iloc[:, :4].values
y = data['species'].values

# Assumption: the species values in provided data file line up with the species target names in sklearn iris dataset
data['species_name'] = iris.target_names[data.species]
species_names = data['species_name'].unique().tolist()
print("species_names=",species_names)

print(X.mean(axis=0))


# Create stratified (i.e., even label represenation) train/test split (80 train; 20 test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(X_train.mean(axis=0))
print(y_test)
# apply scaler to standardize the data as SVM expects
#scaler = StandardScaler()
#X_train_scaled = scaler.fit_transform(X_train, y_train)

#print(X_train_scaled.mean(axis=0))
#print(X_train_scaled.std(axis=0))

svm_model = SVC(kernel="linear") #, C=1000)
#svm_model.fit(X_train_scaled, y_train)
svm_model.fit(X_train, y_train)
y_pred = svm_model.predict(X_test)

#print(f"Training Accuracy: {svm_model.score(X_train, y_train):.2%}")
#print(f"Test Accuracy:     {svm_model.score(X_test, y_test):.2%}")

print("Support vectors per class:", svm_model.n_support_)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=species_names))