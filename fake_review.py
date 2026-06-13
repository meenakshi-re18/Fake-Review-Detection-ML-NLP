import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# Load dataset safely
data = pd.read_csv("deceptive-opinion.csv", encoding='latin-1')

print("Columns:", data.columns)

# Extract correct columns
data = data[['text', 'deceptive']].copy()

# Rename
data.columns = ['review', 'label']

# Convert to string (VERY IMPORTANT)
data['review'] = data['review'].astype(str)

# Remove invalid rows
data = data[data['review'].notna()]
data = data[data['review'].str.strip() != ""]
data = data[data['review'].str.len() > 5]

print("Sample data:\n", data['review'].head())

# Convert labels
data['label'] = data['label'].map({
    'deceptive': 'Fake',
    'truthful': 'Genuine'
})

#full dataset (no balancing)
print("Final dataset size:", len(data))

# Vectorization 
vectorizer = CountVectorizer(ngram_range=(1,2), max_features=3000, stop_words='english')
X = vectorizer.fit_transform(data['review'])

y = data['label']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Models
nb = MultinomialNB()
lr = LogisticRegression(max_iter=200)

nb.fit(X_train, y_train)
lr.fit(X_train, y_train)

# Predictions
nb_pred = nb.predict(X_test)
lr_pred = lr.predict(X_test)

# Naive Bayes Metrics
nb_acc = accuracy_score(y_test, nb_pred)
nb_precision = precision_score(y_test, nb_pred, pos_label='Fake')
nb_recall = recall_score(y_test, nb_pred, pos_label='Fake')
nb_f1 = f1_score(y_test, nb_pred, pos_label='Fake')

# Logistic Regression Metrics
lr_acc = accuracy_score(y_test, lr_pred)
lr_precision = precision_score(y_test, lr_pred, pos_label='Fake')
lr_recall = recall_score(y_test, lr_pred, pos_label='Fake')
lr_f1 = f1_score(y_test, lr_pred, pos_label='Fake')

print("\n===== Naive Bayes =====")
print("Accuracy : {:.2f}%".format(nb_acc*100))
print("Precision: {:.2f}%".format(nb_precision*100))
print("Recall   : {:.2f}%".format(nb_recall*100))
print("F1 Score : {:.2f}%".format(nb_f1*100))

print("\n===== Logistic Regression =====")
print("Accuracy : {:.2f}%".format(lr_acc*100))
print("Precision: {:.2f}%".format(lr_precision*100))
print("Recall   : {:.2f}%".format(lr_recall*100))
print("F1 Score : {:.2f}%".format(lr_f1*100))

print("\nClassification Report (Logistic Regression)")
print(classification_report(y_test, lr_pred))

# Graph
models = ['Naive Bayes', 'Logistic Regression']
acc = [nb_acc, lr_acc]

plt.bar(models, acc)
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.show()

# Prediction system
def predict_review(text):
    vec = vectorizer.transform([str(text)])
    return lr.predict(vec)[0]

while True:
    user = input("\nEnter review (or type 'exit'): ")
    if user.lower() == 'exit':
        break
    print("Prediction:", predict_review(user))