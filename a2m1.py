import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Loading the dataset
df = pd.read_csv(r"ai\student_data.csv")
# Selecting features
X = df[['studytime','absences','failures','G1','G2']]
y = df['G3'].apply(lambda x: 1 if x >= 10 else 0)

# Training and testing test split
X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42)

#Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy_log = accuracy_score(y_test, y_pred)
print("Logistic Regression Accuracy:", accuracy_log)

#confusion matrix
print("confusion matrix:\n", confusion_matrix(y_test, y_pred))