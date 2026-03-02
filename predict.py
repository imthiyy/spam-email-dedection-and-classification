import pickle
import re

# -----------------------------
# Load Saved Model & Vectorizer
# -----------------------------
with open("spam_model.pkl", "rb") as model_file:
    model = pickle.load(model_file)

with open("vectorizer.pkl", "rb") as vec_file:
    vectorizer = pickle.load(vec_file)

# -----------------------------
# Clean Function (same as training)
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

print("📧 Professional Spam Detection System")
print("--------------------------------------")

while True:
    user_input = input("\nEnter your message (type 'exit' to quit): ")

    if user_input.lower() == "exit":
        print("👋 Exiting system...")
        break

    cleaned_input = clean_text(user_input)
    input_vectorized = vectorizer.transform([cleaned_input])

    prediction = model.predict(input_vectorized)
    probability = model.predict_proba(input_vectorized)

    spam_probability = probability[0][1] * 100

    if prediction[0] == 1:
        print(f"🚨 Prediction: SPAM ({spam_probability:.2f}% confidence)")
    else:
        print(f"✅ Prediction: NOT SPAM ({100 - spam_probability:.2f}% confidence)")