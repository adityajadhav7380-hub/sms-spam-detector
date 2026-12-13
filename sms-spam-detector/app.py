"""
Flask web frontend for the SMS Spam Detector.

Run:
    pip install flask pandas scikit-learn nltk
    python app.py
Then open http://127.0.0.1:5000 in your browser.
(Keep this file in the same folder as spam_detector.py)
"""

from flask import Flask, jsonify, render_template, request

from spam_detector import load_data, preprocess, train

app = Flask(__name__)

print("Training model, please wait...")
model, vectorizer = train(load_data())
print("Model ready!")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    message = (request.get_json(silent=True) or {}).get("message", "").strip()
    if not message:
        return jsonify({"error": "Please enter a message."}), 400

    vec = vectorizer.transform([preprocess(message)])
    spam_prob = float(model.predict_proba(vec)[0][1])
    is_spam = spam_prob >= 0.5
    return jsonify({
        "label": "Spam" if is_spam else "Not Spam",
        "is_spam": is_spam,
        "confidence": round((spam_prob if is_spam else 1 - spam_prob) * 100, 2),
        "spam_probability": round(spam_prob * 100, 2),
    })


if __name__ == "__main__":
    app.run(debug=False)
