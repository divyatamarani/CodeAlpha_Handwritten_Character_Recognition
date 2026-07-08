import streamlit as st
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

st.set_page_config(page_title="Handwritten Character Recognition", page_icon="✍️")

st.title("✍️ Handwritten Character Recognition")

# Load dataset
digits = load_digits()

X = digits.data
y = digits.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

st.success(f"Model Accuracy: {accuracy*100:.2f}%")

# Confusion Matrix
cm = confusion_matrix(y_test, predictions)

st.subheader("Confusion Matrix")

fig_cm, ax_cm = plt.subplots(figsize=(4,4))
ax_cm.imshow(cm)

ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")

st.pyplot(fig_cm)

# Classification Report
st.subheader("Classification Report")

report = classification_report(y_test, predictions)

st.text(report)

st.subheader("Test Sample")

index = st.slider("Select Image", 0, len(X_test)-1, 0)

prediction = model.predict([X_test[index]])[0]

fig, ax = plt.subplots()

ax.imshow(X_test[index].reshape(8,8), cmap="gray")
ax.axis("off")

st.pyplot(fig)

st.subheader(f"Predicted Digit: {prediction}")
st.subheader(f"Actual Digit: {y_test[index]}")

st.markdown("---")
st.caption("Built using Scikit-Learn and Streamlit")