# IMPORT LIBRARIES
# Load dataset, split data, build model, and visualize results
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
import pandas as pd
import matplotlib.pyplot as plt

# LOAD THE BREAST CANCER DATASET
# 'data' includes features and target labels
data = load_breast_cancer()

# CREATE A DATAFRAME FOR FEATURES
# Each column corresponds to a measurement from the dataset
df=pd.DataFrame(data.data,columns=data.feature_names)
df.sample(5)


df.info()
df.describe()

# CREATE A DATAFRAME FOR TARGET LABELS
# 0 = malignant, 1 = benign
df2=pd.DataFrame(data.target,columns=['target'])
df2.sample(5)

# VISUALIZE CLASS DISTRIBUTION
# Shows the percentage of each class in the dataset
class_counts=df2["target"].value_counts()
plt.pie(class_counts, labels=class_counts.index, autopct='%1.2f%%', colors=['red', 'green'])

# TRAIN-TEST SPLIT
# 67% training data, 33% testing data
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.33, random_state=42)

# TRAIN GAUSSIAN NAIVE BAYES MODEL
# This algorithm is great for continuous numerical data
model = GaussianNB()
model.fit(X_train, y_train)

# MAKE PREDICTIONS
# Show first 10 predicted labels
y_pred = model.predict(X_test)
print(y_pred[:10])

# CALCULATE MODEL ACCURACY
# Compare predictions with actual labels
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")