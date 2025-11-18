from flask import Flask, render_template, request, jsonify
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

app = Flask(__name__)

# ----------------------------
# TRAIN THE MODEL ON STARTUP
# ----------------------------
def train_model():
    X, y = make_classification(
        n_samples=1000, n_features=2, n_informative=2,
        n_redundant=0, n_repeated=0, n_classes=2,
        n_clusters_per_class=1, random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    conf_mat = confusion_matrix(y_test, y_pred)

    return model, accuracy, conf_mat

model, accuracy, conf_matrix = train_model()

# ----------------------------
# ROUTES
# ----------------------------

@app.route("/")
def home():
    return render_template("index.html", accuracy=accuracy)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        feature1 = float(request.form["feature1"])
        feature2 = float(request.form["feature2"])
        data = np.array([[feature1, feature2]])
        prediction = model.predict(data)[0]

        return jsonify({
            "prediction": int(prediction),
            "message": f"Predicted class: {prediction}"
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
