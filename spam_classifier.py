import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
data = pd.read_csv("spam.csv", encoding="latin-1")

# If using Kaggle dataset
if 'v1' in data.columns:
    data = data[['v1', 'v2']]
    data.columns = ['label', 'message']

# -----------------------------
# 2️⃣ Text Cleaning Function
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

data['message'] = data['message'].apply(clean_text)

# -----------------------------
# 3️⃣ Convert Labels
# -----------------------------
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# -----------------------------
# 4️⃣ Split Data
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data['message'],
    data['label'],
    test_size=0.2,
    random_state=42
)

# -----------------------------
# 5️⃣ TF-IDF Vectorization
# -----------------------------
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

# -----------------------------
# 6️⃣ Train Model
# -----------------------------
model = MultinomialNB()
model.fit(X_train_vectorized, y_train)

# -----------------------------
# 7️⃣ Evaluate Model
# -----------------------------
y_pred = model.predict(X_test_vectorized)

print("✅ Model Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))

print("\n📌 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 8️⃣ User Input Prediction
# -----------------------------
print("\n------ 📧 Spam Detection System ------")

while True:
    user_input = input("\nEnter your message (or type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("👋 Exiting Program...")
        break

    cleaned_input = clean_text(user_input)
    input_vectorized = vectorizer.transform([cleaned_input])
    prediction = model.predict(input_vectorized)

    if prediction[0] == 1:
        print("🚨 Prediction: SPAM")
    else:
        print("✅ Prediction: NOT SPAM")