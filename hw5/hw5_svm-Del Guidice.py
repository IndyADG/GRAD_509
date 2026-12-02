import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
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
species_names = iris.target_names[:2].tolist()  # [0: 'setosa', 1: 'versicolor']

# Assumption #3: from pairwise relationships between features, we get a sense this data is likely linearly separable
data['species_name'] = iris.target_names[data['species']]
sns.pairplot(data, vars=data_features.columns, hue='species_name', kind="scatter")
plt.suptitle('Pairwise Feature Relationships between Setosa and Versicolor')
plt.show()

# Assumption #4: All four features share the same unit (cm), say "standardized", and resulted in 100% accuracy without
# further scaling, so not utilizing Scikit-learn's StandardScaler

### Implement SVM algorithm ###
# Create stratified (i.e., even label representation) train/test split (80 train; 20 test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Use linear kernel, given our pairplot findings above
svm_model = SVC(kernel="linear")
svm_model.fit(X_train, y_train)
y_pred = svm_model.predict(X_test)

### Report SVM results ###
print(f"\nTraining Accuracy: {svm_model.score(X_train, y_train):.1%}")
print(f"Test Accuracy:     {svm_model.score(X_test, y_test):.1%}")

# wanted a more descriptive confusion matrix so wrapped in DataFrame
confusion_matrix = confusion_matrix(y_test, y_pred)
confusion_matrix_w_headers = pd.DataFrame(
    confusion_matrix,
    index=[f"Actual {name}" for name in species_names],
    columns=[f"Predicted {name}" for name in species_names]
)
print("\nConfusion Matrix:\n", confusion_matrix_w_headers)

print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=species_names))

### How to predict species for a new iris sample ###
new_plant = [[5.1, 3.5, 1.4, 0.2]]  # a hypothetical iris sample w/ sepal length, sepal width, petal length, petal width
pred_species = svm_model.predict(new_plant)[0]
print(f"\nPredicted species for {new_plant[0]}: {species_names[pred_species]}")
