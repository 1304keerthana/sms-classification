import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Lasso
from sklearn.model_selection import train_test_split

# -----------------------------
# Title
# -----------------------------
st.title("📩 SMS Spam Detection using Lasso (Feature Selection)")
st.write("This app uses TF-IDF + Lasso Regression to select important features.")

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("spam.csv", encoding='latin-1')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

df = load_data()

st.subheader("📊 Dataset Preview")
st.write(df.head())

# -----------------------------
# TF-IDF Vectorization
# -----------------------------
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['message'])
y = df['label']

total_features = X.shape[1]

st.subheader("🔢 TF-IDF Feature Info")
st.write(f"Total Features Created: **{total_features}**")

# -----------------------------
# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Alpha Selection
# -----------------------------
alpha = st.selectbox("Select Alpha Value", [0.01, 0.1, 1.0])

# -----------------------------
# Train Lasso Model
# -----------------------------
lasso = Lasso(alpha=alpha)
lasso.fit(X_train, y_train)

coefficients = lasso.coef_

non_zero = np.sum(coefficients != 0)
zero = np.sum(coefficients == 0)

# -----------------------------
# Results
# -----------------------------
st.subheader("📈 Lasso Results")

st.write(f"Alpha Value: **{alpha}**")
st.write(f"Non-zero Features: **{non_zero}**")
st.write(f"Eliminated Features: **{zero}**")

# -----------------------------
# Percentage Reduction
# -----------------------------
reduction = ((total_features - non_zero) / total_features) * 100

st.subheader("📉 Feature Reduction")
st.write(f"Reduction Percentage: **{reduction:.2f}%**")

# -----------------------------
# Compare All Alpha Values
# -----------------------------
st.subheader("📊 Comparison of Alpha Values")

alphas = [0.01, 0.1, 1.0]
results = {}

for a in alphas:
    model = Lasso(alpha=a)
    model.fit(X_train, y_train)
    coef = model.coef_
    results[a] = np.sum(coef != 0)

comparison_df = pd.DataFrame({
    "Alpha": list(results.keys()),
    "Selected Features": list(results.values())
})

st.write(comparison_df)

# -----------------------------
# User Input Prediction (Optional)
# -----------------------------
st.subheader("✉️ Try Your Own Message")

user_input = st.text_area("Enter SMS Message")

if st.button("Analyze Message"):
    if user_input.strip() == "":
        st.warning("Please enter a message!")
    else:
        vec_input = vectorizer.transform([user_input])
        prediction = lasso.predict(vec_input)

        if prediction[0] > 0.5:
            st.error("🚨 This message looks like SPAM")
        else:
            st.success("✅ This message looks like HAM (Not Spam)")
