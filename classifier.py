import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

print("📥 Loading dataset from the internet...")

url = "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv"


df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])

print(f"✅ Successfully loaded {len(df)} sample messages.")
print(df.head()) 


X_train, X_test, y_train, y_test = train_test_split(
    df['message'], 
    df['label'], 
    test_size=0.2, 
    random_state=42
)

print("\n🔤 Converting text messages into numerical data...")
vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


print("🤖 Training the Naive Bayes Classifier model...")


model = MultinomialNB()
model.fit(X_train_tfidf, y_train)
print("🎯 Model training complete!")


predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions)

print("\n📊 --- PERFORMANCE METRICS ---")
print(f"Overall Model Accuracy: {accuracy * 100:.2f}%")
print("\nDetailed Report:\n", classification_report(y_test, predictions))


print("\n🔮 --- LIVE INTERACTIVE TEST ---")

def predict_message(custom_message):

    transformed_text = vectorizer.transform([custom_message])
    prediction = model.predict(transformed_text)[0]
    
    print(f"\nMessage: \"{custom_message}\"")
    if prediction == 'spam':
        print("🚨 WARNING: This message looks like a PHISHING/SPAM attack!")
    else:
        print("🟢 SAFE: This looks like a legitimate message.")

predict_message("you have won a free mobile")
predict_message("there is a free contest you have to bring your laptop")