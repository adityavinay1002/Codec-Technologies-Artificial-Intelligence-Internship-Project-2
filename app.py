from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Load the dataset (trained globally once at startup)
try:
    df = pd.read_csv('sms.tsv', sep='\t', header=None, names=['label', 'text'])
    # Convert labels to 1 (spam) and 0 (ham)
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})
except Exception as e:
    print(f"Error loading dataset: {e}")
    # Fallback to extreme basic dataset in case file goes missing
    df = pd.DataFrame({'text': ['spam message', 'ham message'], 'label': [1, 0]})

# Convert text to numbers and train model
cv = TfidfVectorizer(stop_words='english', ngram_range=(1,2))
X_cv = cv.fit_transform(df['text'])
y = df['label']

model = LogisticRegression(class_weight='balanced')
model.fit(X_cv, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    message = data.get('message', '')
    
    if not message.strip():
        return jsonify({'error': 'Please enter a message'}), 400
    
    # Vectorize input and predict
    msg_cv = cv.transform([message])
    result = model.predict(msg_cv)
    
    is_spam = bool(result[0] == 1)
    
    return jsonify({
        'is_spam': is_spam,
        'label': 'Spam Email' if is_spam else 'Not Spam'
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
