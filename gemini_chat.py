from flask import Flask, request, jsonify
import google.generativeai as genai
import os
import pandas as pd
from model_utils import (
    predict_disease,
    predict_disease_proba,
    calculate_risk,
    risk_level,
    explain_prediction
)

app = Flask(__name__)

# ================= Configure Gemini =================
# Replace 'YOUR_API_KEY_HERE' with the key you just copied from Google AI Studio
# بدلي السطر رقم 17 بالكود ده
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)
gemini_model = genai.GenerativeModel("models/gemini-flash-latest")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        symptoms = data.get('symptoms', [])

        if not symptoms:
            return jsonify({"error": "No symptoms provided"}), 400

        # 1. الموديل بيطلع النتايج الأساسية
        disease = predict_disease(symptoms)
        score = calculate_risk(symptoms)
        level = risk_level(score)
        probs = predict_disease_proba(symptoms)
        explanation = explain_prediction(symptoms)

        # 2. الـ Prompt بالإنجليزية (لأداء أفضل) مع أمر الرد بالعربية
        prompt = f"""
System Instruction: Act as a professional medical consultant.
Case Details:
- Patient Symptoms: {', '.join(symptoms)}
- Predicted Condition: {disease}
- Calculated Risk Level: {level}

Your Task:
1. Provide a professional and concise medical summary of this condition.
2. The summary MUST be written in simple, formal Arabic (اللغة العربية الفصحى البسيطة).
3. Strictly do NOT use any emojis or informal language.
4. List three clinical precautions or next steps in Arabic.
5. End with exactly one professional follow-up question in Arabic.
Tone: Human physician, serious, professional, and supportive.
"""

        ai_response = gemini_model.generate_content(prompt)
        ai_summary = ai_response.text

        return jsonify({
            "disease": disease,
            "risk_level": level,
            "risk_score": score,
            "ai_summary": ai_summary,
            "probabilities": [{"disease": d, "probability": float(p)} for d, p in probs[:3]],
            "explanation": explanation
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        message = data.get('message')
        history = data.get('history', [])

        # استمرار الدردشة بنفس التكنيك
        prompt = f"""
System Instruction: Continue this medical consultation as a professional physician.
Constraint: Provide all guidance in formal Arabic. Strictly avoid emojis. Keep it concise and professional.

Conversation History:
{history}

Patient's latest message: {message}
"""
        response = gemini_model.generate_content(prompt)
        return jsonify({"reply": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    except Exception as e:
        return jsonify({"error": str(e)}), 500
@app.route('/symptoms', methods=['GET'])
def get_all_symptoms():
    try:
        from model_utils import columns
        return jsonify({"symptoms": columns})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
if __name__ == '__main__':
    # Running on port 8000 to match the Flutter BASE_URL
    app.run(host='0.0.0.0', port=8000, debug=True)