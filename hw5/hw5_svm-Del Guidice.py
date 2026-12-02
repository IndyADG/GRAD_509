import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report

# Read in data and separate X and label y data for sklearn
data = pd.read_csv('sample_data/Model_5_data.csv')
data_features = data.iloc[:, :4]
X = data_features.values
y = data['species'].values

### Assumptions ###
# Assumption #1: provided data subset are the exact setosa & versicolor entries from the sklearn iris dataset; as
# the count, mean, and std dev both datasets align exactly
print("Provided data count=", data_features.shape[0])
print("Provided data feature means=", data_features.mean(axis=0))
print("Provided data feature std dev=", data_features.std(axis=0))

# Create DataFrame of just setosa & versicolor data from the sklearn iris dataset
iris = datasets.load_iris()
irisdf: pd.DataFrame = pd.DataFrame(data=iris.data, columns=iris.feature_names)
irisdf['species'] = iris.target_names[iris.target]
irisdf_novirg = irisdf[irisdf.species != 'virginica']

print("\nScikit-learn iris data count (no Virginica):", irisdf_novirg.shape[0])
print("Scikit-learn feature means (no Virginica)=", irisdf_novirg.iloc[:, :4].mean(axis=0))
print("Scikit-learn feature std dev (no Virginica)=", irisdf_novirg.iloc[:, :4].std(axis=0))

# Assumption #2: species values in provided data align with target names in sklearn iris dataset; saving for output
#data['species_name'] = iris.target_names[data.species]
species_names = iris.target_names[:2].tolist()  # [0: 'setosa', 1: 'versicolor']

# Assumption #3: All four features share the same unit (cm), say "standardized", and yielded 100% accuracy
# unscaled, so not utilizing Scikit-learn's StandardScaler

### Implement SVM algorithm ###
# Create stratified (i.e., even label represenation) train/test split (80 train; 20 test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

svm_model = SVC(kernel="linear")
svm_model.fit(X_train, y_train)
y_pred = svm_model.predict(X_test)

print(f"\nTraining Accuracy: {svm_model.score(X_train, y_train):.1%}")
print(f"\nTest Accuracy:     {svm_model.score(X_test, y_test):.1%}")

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=species_names))

print("Support vectors per class:", svm_model.n_support_)