# app.py
from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model
model = pickle.load(open("model/house_price_model.pkl", "rb"))

# Define home route
@app.route("/", methods=["GET", "POST"])
def home():
    prediction_text = ""
    
    if request.method == "POST":
        try:
            # Collect input values from form
            # Replace these with the features your model expects
            input_features = []
            for key in request.form.keys():
                value = request.form[key]
                # Convert numerical input to float
                try:
                    value = float(value)
                except:
                    pass
                input_features.append(value)

            # Convert to dataframe (matches model input)
            input_df = pd.DataFrame([input_features], columns=request.form.keys())
            
            # Make prediction
            prediction = model.predict(input_df)[0]
            prediction_text = f"Predicted House Price: ${prediction:,.2f}"
        
        except Exception as e:
            prediction_text = f"Error: {e}"

    return render_template("index.html", prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
