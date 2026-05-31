from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

import pandas as pd
import matplotlib.pyplot as plt

# LOAD DATA
df = pd.read_csv("NEWWWW.csv")

# CLEAN DATA
df.dropna(inplace=True)
df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]

# SAMPLE DATA (IMPORTANT FIX 🚀)
df = df.sample(50000, random_state=42)   # reduce size for speed

# FEATURES
X = df[["Quantity", "UnitPrice"]]
y = df["Country"]

# ENCODE TARGET
le = LabelEncoder()
y = le.fit_transform(y)

# SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------
# MODEL 1
# -------------------
lr = LogisticRegression(max_iter=500)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)

# -------------------
# MODEL 2
# -------------------
dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

# -------------------
# MODEL 3
# -------------------
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
knn_acc = accuracy_score(y_test, knn_pred)

# -------------------
# RESULTS
# -------------------
print("\nACCURACY RESULTS")
print("Logistic Regression:", lr_acc)
print("Decision Tree:", dt_acc)
print("KNN:", knn_acc)

# -------------------
# GRAPH
# -------------------
models = ["LR", "DT", "KNN"]
acc = [lr_acc, dt_acc, knn_acc]

plt.bar(models, acc)
plt.title("Model Comparison")
plt.show()

# BEST MODEL
best = max(lr_acc, dt_acc, knn_acc)

if best == lr_acc:
    print("\nBest Model: Logistic Regression")
elif best == dt_acc:
    print("\nBest Model: Decision Tree")
else:
    print("\nBest Model: KNN")