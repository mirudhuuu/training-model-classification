import joblib, json
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

data = load_wine()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print("wine  train:", round(train_score, 3), " test:", round(test_score, 3))

joblib.dump(model, "wine.joblib")
json.dump({"train": train_score, "test": test_score}, open("wine.json", "w"))