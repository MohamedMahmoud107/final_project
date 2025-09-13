from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

model = joblib.load("student_model.pkl")

label_map = {0: "High Risk", 1: "Medium Risk", 2: "Low Risk"}

df2 = pd.read_csv("student_data.csv")  
mjob_freq_map = df2[['Mjob', 'Mjob_freq']].drop_duplicates().set_index('Mjob')['Mjob_freq'].to_dict()
schoolsup_freq_map = df2[['schoolsup', 'schoolsup_freq']].drop_duplicates().set_index('schoolsup')['schoolsup_freq'].to_dict()

def prepare_features(data):
    Average_Grade = (int(data["G1"]) + int(data["G2"])) / 2
    G_diff = int(data["G2"]) - int(data["G1"])
    attendance = 1 - (int(data["absences"]) / 93)
    Alc_avg = (int(data["Walc"]) + int(data["Dalc"])) / 2
    Edu_mean = (int(data["Fedu"]) + int(data["Medu"])) / 2
    HighEdu = int((int(data["Fedu"]) > 3) | (int(data["Medu"]) > 3))

    Mjob_freq = mjob_freq_map.get(data["Mjob"], df2['Mjob_freq'].mean())
    schoolsup_freq = schoolsup_freq_map.get(data["schoolsup"], df2['schoolsup_freq'].mean())

    features_dict = {
        "studytime": int(data["studytime"]),
        "failures": int(data["failures"]),
        "famrel": int(data["famrel"]),
        "Average_Grade": Average_Grade,
        "G_diff": G_diff,
        "attendance": attendance,
        "Alc_avg": Alc_avg,
        "Edu_mean": Edu_mean,
        "HighEdu": HighEdu,
        "traveltime": int(data["traveltime"]),
        "Mjob_freq": Mjob_freq,
        "schoolsup_freq": schoolsup_freq
    }

    features_df = pd.DataFrame([features_dict])
    print("Features sent to model:\n", features_df)  
    return features_df

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400

        features_df = prepare_features(data)
        pred_num = model.predict(features_df)[0]
        print("Model prediction:", pred_num)  

        prediction = label_map.get(pred_num, str(pred_num))
        return jsonify({"prediction": prediction})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
