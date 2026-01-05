import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
df = pd.read_csv(r"ai\student_data.csv")
#selecting the features
X = df[['studytime', 'absences', 'failures', 'G1', 'G2']]
y = df['G3']
#splitting the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
knn = KNeighborsRegressor(n_neighbors=4)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

#comparison graphs
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Final Score (G3)")
plt.ylabel("Predicted Final Score (G3)")
plt.title("KNN Regression: Actual vs Predicted Scores")
plt.show()

plt.hist(y_pred, bins=10)
plt.xlabel("Predicted Final Score")
plt.ylabel("Frequency")
plt.title("Distribution of Predicted Scores (KNN Regression)")
plt.show()
