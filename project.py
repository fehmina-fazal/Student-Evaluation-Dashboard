import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Student Performance Predictor", layout="wide")

st.title("🎓 Student Performance Predictor System")

@st.cache_data
def load_data():
    return pd.read_csv("student_data.csv")

df = load_data()

features = [
    "assignment1",
    "assignment2",
    "assignment3",
    "quiz1",
    "quiz2",
    "midterm"
]

df["avg_score"] = df[features].mean(axis=1)
df["Result"] = df["avg_score"].apply(lambda x: 1 if x >= 50 else 0)

X = df[features]
y = df["Result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

log_model = LogisticRegression(max_iter=1000)
tree_model = DecisionTreeClassifier(random_state=42)
forest_model = RandomForestClassifier(n_estimators=100, random_state=42)

log_model.fit(X_train, y_train)
tree_model.fit(X_train, y_train)
forest_model.fit(X_train, y_train)

log_acc = accuracy_score(y_test, log_model.predict(X_test))
tree_acc = accuracy_score(y_test, tree_model.predict(X_test))
forest_acc = accuracy_score(y_test, forest_model.predict(X_test))

# DATASET
st.subheader("📂 Dataset Preview")
st.dataframe(df[features].head(20))

# MODEL ACCURACY
st.subheader("📊 Model Accuracy")

acc_df = pd.DataFrame({
    "Model": ["Logistic Regression", "Decision Tree", "Random Forest"],
    "Accuracy": [log_acc, tree_acc, forest_acc]
})

st.dataframe(acc_df)

best_model = max(
    [(log_acc, log_model),
     (tree_acc, tree_model),
     (forest_acc, forest_model)],
    key=lambda x: x[0]
)[1]

st.success("Best Model Selected Automatically")

# PASS FAIL GRAPH
st.subheader("📈 Pass / Fail Distribution")

pass_count = (df["Result"] == 1).sum()
fail_count = (df["Result"] == 0).sum()

fig, ax = plt.subplots()
ax.bar(["Pass", "Fail"], [pass_count, fail_count])
st.pyplot(fig)

# SEARCH STUDENT
st.subheader("🔎 Search Student")

search_val = st.text_input("Enter Student Index")

def get_recommendation(score, pred):
    if pred == 1 and score >= 80:
        return "🌟 Excellent - Keep it up"
    elif pred == 1 and score >= 65:
        return "👍 Good - Minor improvement needed"
    elif pred == 1 and score >= 50:
        return "🙂 Average - You passed but improve more"
    elif pred == 0 and score >= 35:
        return "⚠️ At Risk - Work very hard"
    else:
        return "❌ Fail - Immediate attention required"

if search_val:
    try:
        idx = int(search_val)
        student = df.iloc[[idx]]

        pred = best_model.predict(student[features])[0]
        score = student[features].mean(axis=1).values[0]

        st.write(student)

        st.subheader("Result")
        st.write("PASS" if pred == 1 else "FAIL")

        st.info(get_recommendation(score, pred))

    except:
        st.error("Invalid Index")

# NEW STUDENT PREDICTION
st.subheader("➕ Add New Student")

a1 = st.number_input("Assignment1", 0.0, 100.0, 50.0)
a2 = st.number_input("Assignment2", 0.0, 100.0, 50.0)
a3 = st.number_input("Assignment3", 0.0, 100.0, 50.0)
q1 = st.number_input("Quiz1", 0.0, 100.0, 50.0)
q2 = st.number_input("Quiz2", 0.0, 100.0, 50.0)
m1 = st.number_input("Midterm", 0.0, 100.0, 50.0)

if st.button("Predict Student"):

    new_data = pd.DataFrame([[a1, a2, a3, q1, q2, m1]], columns=features)

    pred = best_model.predict(new_data)[0]
    score = new_data.mean(axis=1).values[0]

    st.subheader("Prediction Result")
    st.write("PASS" if pred == 1 else "FAIL")

    st.info(get_recommendation(score, pred))

    if hasattr(best_model, "predict_proba"):
        prob = best_model.predict_proba(new_data)
        st.write(f"Pass Probability: {prob[0][1]*100:.2f}%")
        st.write(f"Fail Probability: {prob[0][0]*100:.2f}%")

# AT RISK STUDENTS
st.subheader("🚨 At Risk Students")

risk_students = df[df["Result"] == 0]
st.dataframe(risk_students)