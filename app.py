from flask import Flask, request, render_template
import pickle
import numpy as np

# Load trained model + preprocessors
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
imputer = pickle.load(open("imputer.pkl", "rb"))

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")   # frontend form

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Collect input from HTML form
        time = float(request.form["time"])
        amount = float(request.form["amount"])

        # For simplicity → V1..V28 set to 0
        v_features = [0.0] * 28

        # Create single input row
        features = [time, amount] + v_features
        features = np.array(features).reshape(1, -1)

        # Apply preprocessing (same order as training)
        features = imputer.transform(features)
        features[:, 1] = scaler.transform(features[:, 1].reshape(-1, 1)).ravel()  # scale amount
        features[:, 0] = scaler.transform(features[:, 0].reshape(-1, 1)).ravel()  # scale time

        # Predict
        prediction = model.predict(features)[0]

        # Output result
        if prediction == 1:
            result = "⚠️ Fraudulent Transaction Detected!"
        else:
            result = "✅ Legitimate Transaction"

        return render_template("index.html", prediction=result)

    except Exception as e:
        return str(e)

if __name__ == "__main__":
    app.run(debug=True)

