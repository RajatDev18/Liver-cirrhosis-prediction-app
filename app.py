import pandas as pd
import joblib
from flask import Flask, request, render_template
import os

app = Flask(__name__)

model = joblib.load("model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = {
            'N_Days': int(request.form['N_Days']),
            'Status': request.form['Status'],
            'Drug': request.form['Drug'],
            'Age': int(request.form['Age']),
            'Sex': int(request.form['Sex']),
            'Ascites': int(request.form['Ascites']),
            'Hepatomegaly': int(request.form['Hepatomegaly']),
            'Spiders': int(request.form['Spiders']),
            'Edema': request.form['Edema'],
            'Bilirubin': float(request.form['Bilirubin']),
            'Cholesterol': float(request.form['Cholesterol']),
            'Albumin': float(request.form['Albumin']),
            'Copper': float(request.form['Copper']),
            'Alk_Phos': float(request.form['Alk_Phos']),
            'SGOT': float(request.form['SGOT']),
            'Tryglicerides': float(request.form['Tryglicerides']),
            'Platelets': float(request.form['Platelets']),
            'Prothrombin': float(request.form['Prothrombin'])
        }

        cols = ['N_Days', 'Status', 'Drug', 'Age', 'Sex', 'Ascites', 'Hepatomegaly', 
                'Spiders', 'Edema', 'Bilirubin', 'Cholesterol', 'Albumin', 'Copper', 
                'Alk_Phos', 'SGOT', 'Tryglicerides', 'Platelets', 'Prothrombin']
        
        df = pd.DataFrame([features], columns=cols)

        prediction_index = model.predict(df)[0]
        
        stages = {
            0: {
                'title': 'Stage 1: Compensated / Early',
                'color': '#6E7F4E',
                'desc': 'Signs of functional stability. Early intervention recommended.',
                'class': 'stage-1'
            },
            1: {
                'title': 'Stage 2: Mild–Moderate Fibrosis',
                'color': '#C9A44C',
                'desc': 'Caution required. Signs of fibrosis progression.',
                'class': 'stage-2'
            },
            2: {
                'title': 'Stage 3: Advanced Fibrosis',
                'color': '#C46A2B',
                'desc': 'Action required. Significant fibrosis detected.',
                'class': 'stage-3'
            }
        }
        
        if prediction_index == 3:
             result = {
                'title': 'Stage 4: Decompensated Cirrhosis',
                'color': '#7A1F2B',
                'desc': 'Critical condition. Severe tissue damage.',
                'class': 'stage-4'
            }
        else:
            result = stages.get(prediction_index, stages[0])
            
        display_features = features.copy()
        display_features['Sex'] = 'Male' if features['Sex'] == 1 else 'Female'
        display_features['Ascites'] = 'Yes' if features['Ascites'] == 1 else 'No'
        display_features['Hepatomegaly'] = 'Yes' if features['Hepatomegaly'] == 1 else 'No'
        display_features['Spiders'] = 'Yes' if features['Spiders'] == 1 else 'No'
        
        edema_map = {'N': 'No Edema', 'S': 'Edema (No Diuretics)', 'Y': 'Edema (Diuretics)'}
        display_features['Edema'] = edema_map.get(features['Edema'], features['Edema'])
        
        status_map = {'C': 'Censored (Alive)', 'CL': 'Censored (Tx)', 'D': 'Death'}
        display_features['Status'] = status_map.get(features['Status'], features['Status'])
        return render_template('result.html', result=result, form_data=display_features)

    except Exception as e:
        return render_template('result.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True, port=5000)
