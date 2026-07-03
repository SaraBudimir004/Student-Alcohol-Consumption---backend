from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

app = Flask(__name__)
CORS(app)

# Učitavanje
data = pd.read_csv("data/student-mat.csv")
# Učitavanje treiniranih modela
# Model_A= zna predvidjeti ocjenu Model_B= koristi lifestyle varijable clf=položio/pao
model_A = tf.keras.models.load_model("artifacts/advanced_model.keras")
model_B = tf.keras.models.load_model("artifacts/lifestyle_model.keras")
clf = joblib.load("artifacts/classification_model.pkl")

scaler_X_A = joblib.load("artifacts/std_scaler_X.pkl")
scaler_y_A = joblib.load("artifacts/std_scaler_y.pkl")

scaler_X_B = joblib.load("artifacts/std_scaler_X_lifestyle.pkl")
scaler_y_B = joblib.load("artifacts/std_scaler_y_lifestyle.pkl")

le_sex = joblib.load("artifacts/le_sex.pkl")
le_sex_b = joblib.load("artifacts/le_sex_lifestyle.pkl")

X_cols_A = joblib.load("artifacts/X_cols_A.pkl")
X_cols_B = joblib.load("artifacts/X_cols_B.pkl")


# Feature Engineering
def add_features(df):
    df = df.copy()

    # prosječni alkohol
    df['alcohol_index'] = (df['Dalc'] + df['Walc']) / 2

    # alkohol i učenje (manje učenja + više alkohola = veći utjecaj)
    df['alc_x_study'] = df['alcohol_index'] * (5 - df['studytime'])

    # alkohol i izlazak
    df['alc_x_goout'] = df['alcohol_index'] * df['goout']

    # alkohol i neuspjesi
    df['alc_x_failures'] = df['alcohol_index'] * (df['failures'] + 1)

    # ukupni risk score (kombinacija ponašanja)
    df['risk_score'] = (
        df['alcohol_index'] * 0.4 +
        df['goout'] * 0.2 +
        df['failures'] * 0.4
    )

    return df

data = add_features(data)

def validate_input(input_data):

    required_fields = [
        "age",
        "sex",
        "studytime",
        "failures",
        "absences",
        "Dalc",
        "Walc",
        "goout",
        "freetime",
        "famrel",
        "Medu"
    ]

    missing = [f for f in required_fields if f not in input_data]

    if missing:
        return {
            "error": "Missing required fields",
            "missing_fields": missing
        }

    return None

# Informacije o datasetu
@app.route("/api/dataset-info", methods=["GET"])
def dataset_info():
    return jsonify({
        "rows": len(data),
        "columns": list(data.columns),
        "missing": data.isnull().sum().to_dict()
    })


@app.route("/api/charts", methods=["GET"])
def charts():
    return jsonify({
        # što najviše utječe na ocjenu
        "corr_with_G3": data.corr(numeric_only=True)["G3"].sort_values(ascending=False).to_dict(),
        #prosječni alkohol
        "avg_alcohol": data["alcohol_index"].mean(),
        # prosječna ocjena
        "avg_grade": data["G3"].mean()
    })

# Model A
@app.route("/api/predict/modelA", methods=["POST"])
def predict_A():

    input_data = request.json
    error = validate_input(input_data)
    if error:
        return jsonify(error), 400

    df = pd.DataFrame([input_data])
    df = add_features(df)

    df["sex"] = le_sex.transform(df["sex"])
    # uzima samo kolone koje je model naučio
    X = df[X_cols_A]
    # standardizira podatke (isto kao u treningu)
    X_scaled = scaler_X_A.transform(X)

    pred = model_A.predict(X_scaled)
    pred = scaler_y_A.inverse_transform(pred)

    return jsonify({
        "model": "A",
        "prediction": float(pred[0][0])
    })


# Model B
@app.route("/api/predict/modelB", methods=["POST"])
def predict_B():

    input_data = request.json
    error = validate_input(input_data)
    if error:
        return jsonify(error), 400

    df = pd.DataFrame([input_data])
    df = add_features(df)

    df["sex"] = le_sex_b.transform(df["sex"])

    X = df[X_cols_B]
    X_scaled = scaler_X_B.transform(X)

    pred = model_B.predict(X_scaled)
    pred = scaler_y_B.inverse_transform(pred)

    return jsonify({
        "model": "B",
        "prediction": float(pred[0][0])
    })


# Klasifikacija
@app.route("/api/predict/classification", methods=["POST"])
def predict_class():

    input_data = request.json
    error = validate_input(input_data)
    if error:
        return jsonify(error), 400

    df = pd.DataFrame([input_data])
    df = add_features(df)

    df["sex"] = le_sex.transform(df["sex"])
    # uzima samo kolone koje je model naučio
    X = df[X_cols_A]
    pred = clf.predict(X)

    return jsonify({
        "pass": bool(pred[0])
    })


#risk score (low / medium / high)
@app.route("/api/risk-score", methods=["POST"])
def risk_score():

    input_data = request.json
    error = validate_input(input_data)
    if error:
        return jsonify(error), 400

    df = pd.DataFrame([input_data])
    # ovdje se kreiraju nove varijable
    df = add_features(df)

    score = float(df["risk_score"].values[0])

    return jsonify({
        "risk_score": score,
        "risk_level": (
            "low" if score < 2 else
            "medium" if score < 4 else
            "high"
        )
    })


# Usporedba prosjecneo cjene ucenika s viksokom/niskom konzumacijom alkohola (podjela prema medijanu alcohol_index)(graf)
@app.route("/api/alcohol-impact", methods=["GET"])
def alcohol_impact():

    high = data[data["alcohol_index"] > data["alcohol_index"].median()]["G3"].mean()
    low = data[data["alcohol_index"] <= data["alcohol_index"].median()]["G3"].mean()

    # Računamo razliku prosječnih ocjena između low i high grupe
    difference = low - high

    return jsonify({
        "high_alcohol_avg": float(high),   # prosječna ocjena učenika s visokim alkoholom
        "low_alcohol_avg": float(low),     # prosječna ocjena učenika s niskim alkoholom
        "difference": float(difference)    # razlika između grupa
    })

#vraća odnos alkohola i ocjene (G3) po grupama(graf)
@app.route("/api/alcohol-breakdown", methods=["GET"])
def alcohol_breakdown():

    # Dalc (radni dan alkohol = prosjek ocjene)
    dalc_vs_g3 = data.groupby("Dalc")["G3"].mean().to_dict()

    # Walc (vikend alkohol = prosjek ocjene)
    walc_vs_g3 = data.groupby("Walc")["G3"].mean().to_dict()

    return jsonify({
        "dalc_vs_g3": dalc_vs_g3,
        "walc_vs_g3": walc_vs_g3
    })

# Prikazuje sto pozitivno / negativno utjece na ocjenu (grafikon)
@app.route("/api/top-factors", methods=["GET"])
def top_factors():
    corr = data.corr(numeric_only=True)["G3"].sort_values(ascending=False)

    return jsonify({
        "positive": corr.head(5).to_dict(),
        "negative": corr.tail(5).to_dict()
    })


# Obrađuje podatke učenika i vraća predviđenu ocjenu i razinu rizika
@app.route("/api/student-analysis", methods=["POST"])
def student_analysis():

    input_data = request.json
    error = validate_input(input_data)
    if error:
        return jsonify(error), 400

    df = pd.DataFrame([input_data])
    df = add_features(df)

    df["sex"] = le_sex.transform(df["sex"])

    X = df[X_cols_A]
    X_scaled = scaler_X_A.transform(X)

    pred = model_A.predict(X_scaled)
    pred = scaler_y_A.inverse_transform(pred)

    risk = float(df["risk_score"].values[0])

    return jsonify({
        "predicted_grade": float(pred[0][0]),
        "risk_score": risk,
        "risk_level": (
            "low" if risk < 2 else
            "medium" if risk < 4 else
            "high"
        )
    })

# MODEL EVALUATION
@app.route("/api/model-evaluation", methods=["GET"])
def model_evaluation():

    df_eval = add_features(data.copy())

    # MODEL A
    df_eval["sex"] = le_sex.transform(df_eval["sex"])
    #Ulazne varijable
    X_A = df_eval[X_cols_A]
    y_true = df_eval["G3"]
    #Normalizacija podataka
    X_A_scaled = scaler_X_A.transform(X_A)

    pred_A = model_A.predict(X_A_scaled)
    pred_A = scaler_y_A.inverse_transform(pred_A)

    # MODEL B
    df_eval_b = add_features(data.copy())
    df_eval_b["sex"] = le_sex_b.transform(df_eval_b["sex"])
    # Ulazne varijable
    X_B = df_eval_b[X_cols_B]
    # Normalizacija podataka
    X_B_scaled = scaler_X_B.transform(X_B)

    pred_B = model_B.predict(X_B_scaled)
    pred_B = scaler_y_B.inverse_transform(pred_B)

    # prosječna greška u “bodovima ocjene”
    rmse_A = np.sqrt(mean_squared_error(y_true, pred_A))
    # prosječna apsolutna greška (koliko model fali)
    rmse_B = np.sqrt(mean_squared_error(y_true, pred_B))

    return jsonify({
        "model_A": {
            "MAE": float(mean_absolute_error(y_true, pred_A)),
            "RMSE": float(rmse_A),
            "R2": float(r2_score(y_true, pred_A))
        },
        "model_B": {
            "MAE": float(mean_absolute_error(y_true, pred_B)),
            "RMSE": float(rmse_B),
            "R2": float(r2_score(y_true, pred_B))
        }
    })


# RUN APP
if __name__ == "__main__":
    app.run(debug=True)