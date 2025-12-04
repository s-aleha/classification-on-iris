import streamlit as st
import pandas as pd
import pickle

@st.cache_resource
def load_model():
    with open("iris_tree_model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

model = load_model()

st.title("Iris Flower Classification App")

st.sidebar.header("Input Measurements")

def user_input():
    sepal_length = st.sidebar.number_input("Sepal Length", 0.0, 10.0, 5.1)
    sepal_width = st.sidebar.number_input("Sepal Width", 0.0, 10.0, 3.5)
    petal_length = st.sidebar.number_input("Petal Length", 0.0, 10.0, 1.4)
    petal_width = st.sidebar.number_input("Petal Width", 0.0, 10.0, 0.2)
    data = {
        "sepal length (cm)": sepal_length,
        "sepal width (cm)": sepal_width,
        "petal length (cm)": petal_length,
        "petal width (cm)": petal_width
    }
    return pd.DataFrame([data])

df = user_input()

st.subheader("Your Input")
st.write(df)

prediction = model.predict(df)
proba = model.predict_proba(df)

st.subheader("Predicted Species")
st.write(prediction[0])

st.subheader("Prediction Probabilities")
st.write(pd.DataFrame(proba, columns=model.classes_))
