# Importing libraries
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
# Importing sklearn libraries for creating various classification model
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn import svm
from sklearn.metrics import accuracy_score

# Loading the breast cancer data
bs = load_breast_cancer()

# Checking the Feature names in the dataset
x = bs.feature_names
print(x)

# Checking the Target names in the dataset
y = bs.target_names
print("*"*30)
print(y)
print("*"*30)

# Splitting the dataset into train and test data
# Using 70% for training and rest for testing
x_train, x_test, y_train, y_test = train_test_split(bs.data, bs.target,  test_size=0.3, random_state=1)

# Making Support Vector Classifier
clf = svm.SVC(kernel='linear')
clf.fit(x_train, y_train)
predic = clf.predict(x_test)
# Checking its accuracy
print("SVM", accuracy_score(y_test, predic)*100)

# Making Decision Tree classifier
clf = DecisionTreeClassifier(criterion='entropy', min_samples_split=50, random_state=1)
clf.fit(x_train, y_train)
predic = clf.predict(x_test)
# Checking its accuracy
print("Decision tree", accuracy_score(y_test, predic)*100)

# Making KNN Classifier
clf = KNeighborsClassifier(n_neighbors=10)
clf.fit(x_train, y_train)
predic = clf.predict(x_test)
# Checking its accuracy
print("KNN", accuracy_score(y_test, predic)*100)

# Making Logistic Regression model
# liblinear was scikit-learn's default solver when this was written (2019)
clf = LogisticRegression(solver='liblinear')
clf.fit(x_train, y_train)
predic = clf.predict(x_test)
# Checking its accuracy
print("Logistic regression", accuracy_score(y_test, predic)*100)

# Making Naive Bayes predicting model
clf = GaussianNB()
clf.fit(x_train, y_train)
predic = clf.predict(x_test)
# Checking its accuracy
print("Gaussian naive Bayes", accuracy_score(y_test, predic)*100)


# CONCLUSION - SVM and logistic regression tie at 95.32% on this split.
# The test set has 171 samples, so naive Bayes (94.74%) is only one sample behind.
