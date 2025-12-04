import pandas as pd
import string
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords

# Download NLTK resources
nltk.download('stopwords')

df=pd.read_csv("spam.csv",encoding="latin1")

X=df["text"]
print("features:\n")
print(X)
y=df["type"].str.lower().replace({'ham':"ham",'spam':"spam"})
print("\nlabels:\n")
print(y)

def clean_text(text):
    # Convert to lowercase
    text = text.lower()
    # Remove Numbers
    text = re.sub(r'\d+', '', text)
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stopwords.words('english')]
    return ' '.join(words)

X_cleaned = X.apply(clean_text)
print("\nCleaned features:\n")
print(X_cleaned)


X_train, X_test, y_train, y_test = train_test_split(
    X_cleaned, y, test_size=0.2, random_state=42, stratify=y
)


cv = CountVectorizer()
X_traincv = cv.fit_transform(X_train)
X_testcv = cv.transform(X_test)


model = MultinomialNB()
model.fit(X_traincv, y_train)


y_pred = model.predict(X_testcv)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"]) 
print(acc)
print("Confusion Matrix:\n", cm)
