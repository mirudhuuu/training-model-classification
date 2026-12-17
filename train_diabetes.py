import joblib, json
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge

data = load_diabetes()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, random_state=42)

model = Ridge()
model.fit(X_train, y_train)

train_score = model.score(X_train, y_train)   # R2
test_score = model.score(X_test, y_test)      # R2
print("diabetes  train:", round(train_score, 3), " test:", round(test_score, 3))

joblib.dump(model, "diabetes.joblib")
json.dump({"train": train_score, "test": test_score}, open("diabetes.json", "w"))