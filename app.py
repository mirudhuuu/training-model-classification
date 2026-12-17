import streamlit as st
import joblib, json
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits, load_diabetes

datasets = {
    "iris": load_iris(),
    "wine": load_wine(),
    "breast_cancer": load_breast_cancer(),
    "digits": load_digits(),
    "diabetes": load_diabetes(),
}

st.title("Is my training good?")
name = st.selectbox("Choose dataset", list(datasets))

model = joblib.load(name + ".joblib")
result = json.load(open(name + ".json"))

st.write("Train score:", round(result["train"], 3))
st.write("Test score:", round(result["test"], 3))

if result["train"] - result["test"] > 0.1:
    st.warning("Overfitting: the model did much better on train than on test")
else:
    st.success("Training looks good")

data = datasets[name]
row = st.number_input("Pick a row number", 0, len(data.data) - 1, 0, step=1)
predicted = model.predict([data.data[row]])[0]
actual = data.target[row]

st.write("Predicted:", round(float(predicted), 2))
st.write("Actual:", round(float(actual), 2))