import joblib, json
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# dataset name -> (data, type of problem)
datasets = {
    "iris": (load_iris(), "classification"),
    "wine": (load_wine(), "classification"),
    "breast_cancer": (load_breast_cancer(), "classification"),
    "digits": (load_digits(), "classification"),
    "diabetes": (load_diabetes(), "regression"),
}

results = {}

for name, (data, task) in datasets.items():
    X = data.data
    y = data.target

    # split: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # choose model
    if task == "classification":
        model = RandomForestClassifier(random_state=42)
    else:
        model = RandomForestRegressor(random_state=42)

    # train
    model.fit(X_train, y_train)

    # validate (accuracy for classification, R2 for regression)
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)

    # save model and scores
    joblib.dump(model, name + ".joblib")
    results[name] = {"task": task, "train": train_score, "test": test_score}
    print(name, "train:", round(train_score, 3), "test:", round(test_score, 3))

json.dump(results, open("results.json", "w"))