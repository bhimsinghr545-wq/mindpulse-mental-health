# MindPulse - AI Mental Health Assessment & Analytics Platform

MindPulse is a web application that evaluates workplace stress, lifestyle patterns, and mental health risk indices using a trained Random Forest Machine Learning classifier.

## 🚀 Technologies Used
- **Backend**: Python, Flask, Gunicorn
- **Machine Learning**: Scikit-Learn (Random Forest Classifier), Pandas, NumPy, Joblib
- **Frontend**: HTML5, Vanilla CSS3 (Emerald & Teal Dark Glassmorphic Design System), JavaScript (ES6+), Chart.js
- **Reporting**: ReportLab (PDF Generation)

---

## 🛠️ Running Locally

1. **Clone the repository**:
   ```bash
   git clone <your-repository-url>
   cd mental-health-survey
   ```

2. **Create and activate virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Flask application**:
   ```bash
   python app.py
   ```

5. Open your browser and navigate to `http://localhost:5000`.

---

## 🌐 Deploying to Render

1. **Push your code to GitHub**.
2. Go to [Render Dashboard](https://dashboard.render.com/) and click **New +** -> **Web Service**.
3. Connect your GitHub repository.
4. Configure the Web Service settings:
   - **Environment**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app`
5. Click **Deploy Web Service**.

---

## 📁 Project Structure

```
mental health and survey/
├── app.py                      # Main Flask backend application & PDF engine
├── train_model.py              # ML model training script & synthetic dataset generator
├── model.pkl                   # Pre-trained Random Forest Classifier model payload
├── mental_health_survey.csv    # Workplace survey benchmark dataset
├── Procfile                    # Render/Heroku WSGI production start command
├── requirements.txt            # Production Python package dependencies
├── .gitignore                  # Git ignore definitions
├── templates/                  # Jinja2 HTML Templates
│   ├── index.html              # Home page
│   ├── survey.html             # 4-Step Interactive Assessment Survey
│   ├── result.html             # Risk Evaluation & Helpline Results Page
│   ├── wellness_insights.html  # Personalized Wellness Needs Dashboard
│   ├── analysis.html           # Advanced Global Analytics Dashboard
│   └── about.html              # ML Model Performance Comparison
└── static/                     # Static Web Assets
    ├── css/style.css           # Global Glassmorphic CSS Design System
    └── js/script.js            # Dynamic UI, Stepper Form & Chart.js Engine
```

---

## 📄 License & Medical Disclaimer
This application is created strictly for educational and self-awareness purposes. It is not a clinical medical diagnostic tool.
