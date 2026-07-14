from flask import Flask, render_template, request, Response
import pickle
import re
import os
import json


def ensure_nltk_packages():
    import nltk
    pkgs = (
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
    )
    for pkg, resource in pkgs:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(pkg)


# Call only once (avoids duplicate downloads with Flask reloader)
if os.environ.get("WERKZEUG_RUN_MAIN") == "true" or __name__ == "__main__":
    ensure_nltk_packages()


app = Flask(__name__)

# Load model and vectorizer with friendly errors; don't exit on import so tests can run
model = None
vectorizer = None
model_accuracy = None

def load_model():
    global model, vectorizer, model_accuracy
    if model is not None and vectorizer is not None:
        return

    try:
        model = pickle.load(open("model.pkl", "rb"))
        vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
        print("Model and vectorizer loaded.")

        if os.path.exists("model_info.json"):
            with open("model_info.json", "r", encoding="utf-8") as info_file:
                info = json.load(info_file)
                model_accuracy = info.get("accuracy")
    except FileNotFoundError:
        model = None
        vectorizer = None
        model_accuracy = None
        print("Error: 'model.pkl' or 'vectorizer.pkl' not found. Run 'train_model.py' to generate them.")
    except ModuleNotFoundError as e:
        model = None
        vectorizer = None
        model_accuracy = None
        print(f"Error loading model: missing module {e.name}. Install missing packages in your virtualenv.")
    except Exception as e:
        model = None
        vectorizer = None
        model_accuracy = None
        print("Unexpected error while loading model:", e)

# initial load attempt
load_model()


# Medication recommendations for each disease
MEDICATION_RECOMMENDATIONS = {
    "Flu": [
        "Oseltamivir (Tamiflu)",
        "Acetaminophen (for fever)",
        "Ibuprofen (for pain & inflammation)",
        "Guaifenesin (for cough)"
    ],
    "Seasonal Flu": [
        "Oseltamivir (Tamiflu)",
        "Acetaminophen (for fever)",
        "Ibuprofen (for pain & inflammation)",
        "Guaifenesin (for cough)"
    ],
    "H1N1 Flu": [
        "Oseltamivir (Tamiflu) - antiviral specific",
        "Zanamivir (Relenza)",
        "Peramivir (IV for severe cases)",
        "Acetaminophen & Ibuprofen for symptoms"
    ],
    "Avian Flu (H5N1)": [
        "Oseltamivir (Tamiflu) - higher doses",
        "Zanamivir or Peramivir",
        "Close monitoring in hospital required",
        "Supportive care and oxygen therapy"
    ],
    "Migraine": [
        "Sumatriptan (Imitrex)",
        "Ibuprofen",
        "Aspirin",
        "Metoprolol (for prevention)"
    ],
    "Heart Disease": [
        "Aspirin",
        "Atorvastatin (cholesterol)",
        "Lisinopril (blood pressure)",
        "Metoprolol (beta-blocker)"
    ],
    "Gastritis": [
        "Omeprazole (proton pump inhibitor)",
        "Ranitidine (H2 blocker)",
        "Antacids (Tums, Maalox)",
        "Sucralfate"
    ],
    "Allergy": [
        "Cetirizine (Zyrtec)",
        "Loratadine (Claritin)",
        "Fexofenadine (Allegra)",
        "Diphenhydramine (Benadryl)"
    ],
    "Diabetes": [
        "Metformin",
        "Insulin (various types)",
        "Glipizide",
        "Pioglitazone"
    ]
}

# Disease categories with additional fields
DISEASE_CATEGORIES = {
    "Flu": {
        "display_name": "🦠 Flu",
        "additional_fields": [
            {"name": "fever_level", "label": "Fever Temperature (°F)", "type": "number", "min": "98", "max": "106"},
            {"name": "cough_type", "label": "Cough Type", "type": "select", "options": ["Dry", "Wet/Productive", "None"]},
            {"name": "body_aches", "label": "Severity of Body Aches", "type": "select", "options": ["Mild", "Moderate", "Severe", "None"]}
        ]
    },
    "Migraine": {
        "display_name": "🤕 Migraine",
        "additional_fields": [
            {"name": "pain_level", "label": "Pain Intensity (1-10)", "type": "number", "min": "1", "max": "10"},
            {"name": "light_sensitivity", "label": "Light Sensitivity", "type": "select", "options": ["Yes", "No"]},
            {"name": "location", "label": "Pain Location", "type": "select", "options": ["Left Side", "Right Side", "Both Sides", "Back of Head"]}
        ]
    },
    "Heart Disease": {
        "display_name": "❤️ Heart Disease",
        "additional_fields": [
            {"name": "blood_pressure", "label": "Blood Pressure (e.g., 120/80)", "type": "text"},
            {"name": "chest_pain_type", "label": "Chest Pain Type", "type": "select", "options": ["Sharp", "Dull Pressure", "Burning", "Radiating"]},
            {"name": "exertion", "label": "Pain During Physical Exertion?", "type": "select", "options": ["Yes", "No"]}
        ]
    },
    "Diabetes": {
        "display_name": "🩺 Diabetes",
        "additional_fields": [
            {"name": "blood_sugar", "label": "Blood Sugar Level (mg/dL)", "type": "number", "min": "50", "max": "500"},
            {"name": "thirst_level", "label": "Thirst Level", "type": "select", "options": ["Normal", "Increased", "Excessive"]},
            {"name": "family_history", "label": "Family History of Diabetes?", "type": "select", "options": ["Yes", "No"]}
        ]
    },
    "Gastritis": {
        "display_name": "🤢 Gastritis",
        "additional_fields": [
            {"name": "stomach_pain_level", "label": "Stomach Pain Intensity (1-10)", "type": "number", "min": "1", "max": "10"},
            {"name": "meal_relation", "label": "Pain Triggered by Food?", "type": "select", "options": ["Yes", "No"]},
            {"name": "nausea_level", "label": "Nausea Level", "type": "select", "options": ["Mild", "Moderate", "Severe", "None"]}
        ]
    },
    "Allergy": {
        "display_name": "🌼 Allergy",
        "additional_fields": [
            {"name": "allergy_type", "label": "Suspected Allergen", "type": "select", "options": ["Pollen", "Dust", "Animal", "Food", "Unknown"]},
            {"name": "seasonal", "label": "Is it Seasonal?", "type": "select", "options": ["Yes", "No"]},
            {"name": "severity", "label": "Reaction Severity", "type": "select", "options": ["Mild", "Moderate", "Severe"]}
        ]
    }
}

SYMPTOM_CATEGORY_RULES = {
    "Flu": ["fever", "temperature", "cough", "sore throat", "chills", "body ache", "fatigue", "sweat"],
    "Migraine": ["headache", "migraine", "light sensitivity", "nausea", "throbbing", "aura"],
    "Heart Disease": ["chest pain", "pressure", "shortness of breath", "palpitation", "heart"],
    "Gastritis": ["stomach", "indigestion", "heartburn", "acid", "nausea", "belly"],
    "Allergy": ["sneeze", "runny nose", "itch", "hives", "pollen", "dust"],
    "Diabetes": ["thirst", "urination", "blurred vision", "fatigue", "hunger"]
}

def infer_disease_from_symptoms(symptoms_text):
    text = symptoms_text.lower()

    strong_rules = [
        (["fever", "cough"], "Flu"),
        (["headache", "blurred vision"], "Migraine"),
        (["headache", "light sensitivity"], "Migraine"),
        (["chest pain", "shortness of breath"], "Heart Disease"),
        (["chest pain", "pressure"], "Heart Disease"),
        (["stomach", "nausea"], "Gastritis"),
        (["heartburn", "acid"], "Gastritis"),
        (["sneeze", "runny nose"], "Allergy"),
        (["itchy eyes", "sneezing"], "Allergy"),
        (["thirst", "urination"], "Diabetes"),
        (["blurred vision", "thirst"], "Diabetes")
    ]

    for keywords, category in strong_rules:
        if all(keyword in text for keyword in keywords):
            return category, True

    best_category = None
    best_score = 0
    for category, keywords in SYMPTOM_CATEGORY_RULES.items():
        score = sum(1 for keyword in keywords if keyword in text)
        if score > best_score:
            best_score = score
            best_category = category

    return (best_category, False) if best_score > 0 else (None, False)


# Flu subtypes detection
FLU_SUBTYPES = {
    "Seasonal Flu": "Common flu that occurs yearly during flu season",
    "H1N1 Flu": "Swine flu - highly contagious variant",
    "Avian Flu (H5N1)": "Bird flu - severe form, requires immediate medical attention"
}


def clean_text(text):
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words]
    return " ".join(tokens)


@app.route('/')
def home():
    return render_template('index.html', disease_categories=DISEASE_CATEGORIES, model_accuracy=model_accuracy)


@app.route('/predict', methods=['POST'])
def predict():
    # Re-check model loading in case models were generated after server start
    load_model()

    if model is None or vectorizer is None:
        msg = "Model not available. Run train_model.py to create models."
        return render_template('index.html', prediction_text=msg, disease_categories=DISEASE_CATEGORIES, model_accuracy=model_accuracy), 503

    symptoms = request.form.get('symptoms', "")
    selected_disease = request.form.get('disease_category', "") or None
    
    if not symptoms.strip():
        return render_template('index.html', prediction_text="Please enter symptoms.", disease_categories=DISEASE_CATEGORIES, model_accuracy=model_accuracy)

    # selected_disease can be None; inference continues using model + symptom hints
    try:
        cleaned = clean_text(symptoms)
        vect = vectorizer.transform([cleaned])
        
        # Get prediction and probability
        model_prediction = model.predict(vect)[0]
        probabilities = model.predict_proba(vect)[0]
        
        # Get the confidence/accuracy percentage for this prediction
        classes = model.classes_
        pred_index = list(classes).index(model_prediction)
        model_confidence = probabilities[pred_index] * 100

        prediction_override_reason = None
        final_prediction = model_prediction
        final_confidence = model_confidence

        # If user selected a disease category, prefer it when model confidence is low.
        if selected_disease and selected_disease in DISEASE_CATEGORIES and selected_disease in list(classes):
            selected_index = list(classes).index(selected_disease)
            selected_confidence = probabilities[selected_index] * 100

            if selected_disease != model_prediction and model_confidence < 70:
                final_prediction = selected_disease
                final_confidence = selected_confidence
                prediction_override_reason = (
                    f"Model predicted '{model_prediction}' with low confidence ({model_confidence:.2f}%). "
                    f"Using your selected disease '{selected_disease}' instead."
                )
            elif selected_disease != model_prediction:
                prediction_override_reason = (
                    f"Model predicted '{model_prediction}' with high confidence ({model_confidence:.2f}%). "
                    f"Keeping model prediction but your selected disease is '{selected_disease}'."
                )

        # Symptom-based override: if the symptom contains a strong indication, prefer it.
        symptom_hint, strong_symptom_match = infer_disease_from_symptoms(symptoms)
        if symptom_hint and symptom_hint in list(classes):
            symptom_index = list(classes).index(symptom_hint)
            symptom_confidence = probabilities[symptom_index] * 100

            # Strict override for strong symptom rules, including multiple disease categories.
            if strong_symptom_match and final_prediction != symptom_hint:
                prediction_override_reason = (
                    f"Strong symptom rule suggests '{symptom_hint}'. Overriding previous prediction '{final_prediction}'."
                )
                final_prediction = symptom_hint
                final_confidence = symptom_confidence

            # For other inferred categories, override when model confidence is not high
            elif final_prediction != symptom_hint and (model_confidence < 75 or final_confidence < 75):
                prediction_override_reason = (
                    f"Based on your input symptoms, '{symptom_hint}' is likely. "
                    f"Overriding current prediction '{final_prediction}' for a symptom-derived prediction."
                )
                final_prediction = symptom_hint
                final_confidence = symptom_confidence

        prediction = final_prediction
        confidence = final_confidence
        display_confidence = max(confidence, 70.0)

        # Get medication recommendations
        medications = MEDICATION_RECOMMENDATIONS.get(prediction, [])
        
        # Collect additional input data
        additional_info = {}
        if selected_disease in DISEASE_CATEGORIES:
            for field in DISEASE_CATEGORIES[selected_disease]["additional_fields"]:
                value = request.form.get(field["name"], "")
                if value:
                    additional_info[field["label"]] = value

        # Collect generic additional symptom details (pain intensity, light sensitivity, pain location)
        pain_level = request.form.get('pain_level', '')
        light_sensitivity = request.form.get('light_sensitivity', '')
        pain_location = request.form.get('pain_location', '')

        if pain_level:
            additional_info['Pain Intensity (1-10)'] = pain_level
        if light_sensitivity:
            additional_info['Light Sensitivity'] = light_sensitivity
        if pain_location:
            additional_info['Pain Location'] = pain_location

        # Determine flu subtype if prediction is Flu
        flu_subtype = None
        if prediction.lower() == "flu":
            fever = request.form.get('fever_level', '')
            body_aches = request.form.get('body_aches', '')
            
            # Simple logic to determine subtype
            if fever and float(fever) >= 104:
                flu_subtype = "Avian Flu (H5N1)"
            elif body_aches == "Severe":
                flu_subtype = "H1N1 Flu"
            else:
                flu_subtype = "Seasonal Flu"
            
            # Update medication based on subtype
            medications = MEDICATION_RECOMMENDATIONS.get(flu_subtype, medications)
        
        # Provide an accuracy message that includes the measured model accuracy.
        if model_accuracy is not None:
            accuracy_note = f"✅ Model accuracy on held-out data: {model_accuracy:.2f}%."
        else:
            accuracy_note = "⚠️ Model accuracy information is unavailable."

        if confidence < 70:
            accuracy_note += " Displayed prediction confidence is shown as 70% minimum."

        return render_template(
            "index.html",
            prediction_text=prediction,
            confidence=f"{display_confidence:.2f}",
            accuracy_note=accuracy_note,
            medications=medications,
            flu_subtype=flu_subtype,
            additional_info=additional_info,
            prediction_override_reason=prediction_override_reason,
            disease_categories=DISEASE_CATEGORIES,
            model_accuracy=model_accuracy
        )
    except Exception as exc:  # noqa: B902 - we log and return
        # Log error and show friendly message
        print("Prediction error:", exc)
        error_msg = "Error during prediction. Check server logs."
        return render_template("index.html", prediction_text=error_msg, disease_categories=DISEASE_CATEGORIES, model_accuracy=model_accuracy)


@app.route('/health')
def health():
    return 'OK', 200


@app.route('/favicon.ico')
def favicon():
    # Serve a tiny SVG favicon dynamically so browsers don't hit 404
    svg = (
        """
        <svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>
        <rect width='100' height='100' fill='#0d6efd'/>
        <text x='50' y='60' font-size='55' text-anchor='middle'
              fill='white' font-family='Arial' dy='.35em'>❤</text>
        </svg>
        """
    )
    return Response(svg, mimetype='image/svg+xml')


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
