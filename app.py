import os
import datetime
from io import BytesIO
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file, session

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'mindpulse_secret_key_2026_secure')

# Load Model Artifacts
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model.pkl')
DATASET_PATH = os.path.join(BASE_DIR, 'mental_health_survey.csv')

model_payload = None
if os.path.exists(MODEL_PATH):
    model_payload = joblib.load(MODEL_PATH)
    print("Loaded model pipeline successfully.")
else:
    print("Warning: model.pkl not found! Please run train_model.py first.")

def get_dataset_stats():
    if not os.path.exists(DATASET_PATH):
        return {}
    
    df = pd.read_csv(DATASET_PATH)
    total_count = len(df)
    high_risk_count = int((df['treatment'] == 1).sum())
    high_risk_pct = round((high_risk_count / total_count) * 100, 1)
    mod_risk_count = int(((df['stress_level'] >= 5) & (df['stress_level'] <= 7) & (df['treatment'] == 0)).sum())
    mod_risk_pct = round((mod_risk_count / total_count) * 100, 1)
    low_risk_pct = round(100.0 - high_risk_pct - mod_risk_pct, 1)
    if low_risk_pct < 0: low_risk_pct = 0.0

    avg_sleep = round(df['sleep_hours'].mean(), 1)
    avg_stress = round(df['stress_level'].mean(), 1)
    tech_pct = round((df['tech_company'] == 'Yes').mean() * 100, 1)
    avg_risk_score = round(high_risk_pct, 1)
    
    return {
        'total_count': total_count,
        'high_risk_count': high_risk_count,
        'high_risk_pct': high_risk_pct,
        'moderate_risk_pct': mod_risk_pct,
        'low_risk_pct': low_risk_pct,
        'avg_sleep': avg_sleep,
        'avg_stress': avg_stress,
        'tech_pct': tech_pct,
        'avg_risk_score': avg_risk_score
    }

def calculate_factor_contributions(input_dict, risk_percentage):
    """
    Calculate relative risk contribution score (0-100) for visual factor contribution bars on the result page.
    """
    factors = []
    
    # 1. Stress Level
    stress = float(input_dict.get('stress_level', 5))
    stress_contrib = min(100, int((stress / 10.0) * 100))
    factors.append({
        'name': 'Stress Level',
        'value': f"{int(stress)} / 10",
        'percentage': stress_contrib,
        'impact': 'High Contribution' if stress >= 7 else ('Moderate' if stress >= 4 else 'Low Contribution'),
        'badge': 'danger' if stress >= 7 else ('warning' if stress >= 4 else 'success'),
        'icon': '⚡'
    })

    # 2. Nightly Sleep
    sleep = float(input_dict.get('sleep_hours', 7.0))
    if sleep < 5.5:
        sleep_contrib = 90
        sleep_impact = 'High Risk Factor (< 5.5 hrs)'
        sleep_badge = 'danger'
    elif sleep < 7.0:
        sleep_contrib = 55
        sleep_impact = 'Sub-optimal Sleep (5.5-7.0 hrs)'
        sleep_badge = 'warning'
    else:
        sleep_contrib = 20
        sleep_impact = 'Healthy Duration (7+ hrs)'
        sleep_badge = 'success'
    
    factors.append({
        'name': 'Sleep Duration',
        'value': f"{sleep} hrs/night",
        'percentage': sleep_contrib,
        'impact': sleep_impact,
        'badge': sleep_badge,
        'icon': '🌙'
    })

    # 3. Work Interference
    work = input_dict.get('work_interfere', 'Sometimes')
    w_map = {'Often': (95, 'Frequent Interference', 'danger'),
             'Sometimes': (65, 'Moderate Interference', 'warning'),
             'Rarely': (35, 'Mild Interference', 'warning'),
             'Never': (10, 'No Work Interference', 'success')}
    w_info = w_map.get(work, (50, 'Moderate Interference', 'warning'))
    factors.append({
        'name': 'Work Interference',
        'value': work,
        'percentage': w_info[0],
        'impact': w_info[1],
        'badge': w_info[2],
        'icon': '💼'
    })

    # 4. Family History
    fam = input_dict.get('family_history', 'No')
    factors.append({
        'name': 'Family History',
        'value': fam,
        'percentage': 85 if fam == 'Yes' else 15,
        'impact': 'Genetics/Family Risk Present' if fam == 'Yes' else 'No Stated Family Risk',
        'badge': 'danger' if fam == 'Yes' else 'success',
        'icon': '🧬'
    })

    # 5. Physical Activity
    activity = input_dict.get('physical_activity', 'Moderate')
    a_map = {'Low': (80, 'Low Activity Level', 'danger'),
             'Moderate': (40, 'Moderate Active', 'warning'),
             'High': (15, 'High Active', 'success')}
    a_info = a_map.get(activity, (40, 'Moderate Active', 'warning'))
    factors.append({
        'name': 'Physical Activity',
        'value': activity,
        'percentage': a_info[0],
        'impact': a_info[1],
        'badge': a_info[2],
        'icon': '🏃'
    })

    # 6. Remote Work
    remote = input_dict.get('remote_work', 'No')
    factors.append({
        'name': 'Remote Work Context',
        'value': remote,
        'percentage': 60 if remote == 'Yes' else 30,
        'impact': 'Remote Environment' if remote == 'Yes' else 'In-Office Environment',
        'badge': 'warning' if remote == 'Yes' else 'success',
        'icon': '🏠'
    })

    # 7. Care Options Access
    care = input_dict.get('care_options', 'Yes')
    factors.append({
        'name': 'Mental Health Care Access',
        'value': care,
        'percentage': 20 if care == 'Yes' else (80 if care == 'No' else 50),
        'impact': 'Care Options Known' if care == 'Yes' else 'Care Options Unknown/No',
        'badge': 'success' if care == 'Yes' else 'warning',
        'icon': '🏥'
    })

    # 8. Mental Health Benefits
    benefits = input_dict.get('benefits', 'Yes')
    factors.append({
        'name': 'Employer Benefits',
        'value': benefits,
        'percentage': 20 if benefits == 'Yes' else 75,
        'impact': 'Employer Support Available' if benefits == 'Yes' else 'Limited/No Employer Benefits',
        'badge': 'success' if benefits == 'Yes' else 'warning',
        'icon': '🛡️'
    })

    return factors

def generate_personalized_wellness_needs(input_dict, risk_percentage):
    needs = []
    
    # 1. SLEEP IMPROVEMENT / HYGIENE
    sleep = float(input_dict.get('sleep_hours', 7.0))
    sleep_svg = '''<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path></svg>'''
    
    if sleep < 5.5:
        needs.append({
            'id': 'sleep',
            'category': 'Sleep Improvement',
            'title': 'Sleep Improvement Needed',
            'tag': 'Sleep Hygiene',
            'icon': sleep_svg,
            'badge_text': '🔴 High Need',
            'badge_class': 'danger',
            'priority': 4,
            'indicator_pct': 25,
            'indicator_label': 'Sleep Health: Low',
            'description': f'Your average sleep duration ({sleep} hrs) is significantly low. Sleep deprivation impairs emotional resilience. Prioritize 7.5 to 8 hours of restorative sleep.'
        })
    elif sleep < 6.5:
        needs.append({
            'id': 'sleep',
            'category': 'Sleep Improvement',
            'title': 'Sleep Duration Needs Attention',
            'tag': 'Sleep Hygiene',
            'icon': sleep_svg,
            'badge_text': '⚠️ Needs Attention',
            'badge_class': 'warning',
            'priority': 3,
            'indicator_pct': 55,
            'indicator_label': 'Sleep Health: Sub-optimal',
            'description': f'Averaging {sleep} hours/night is sub-optimal. Establishing a consistent wind-down routine and limiting evening screen exposure will improve rest.'
        })
    elif sleep < 7.5:
        needs.append({
            'id': 'sleep',
            'category': 'Sleep Improvement',
            'title': 'Moderate Sleep Duration',
            'tag': 'Sleep Hygiene',
            'icon': sleep_svg,
            'badge_text': '🟡 Moderate',
            'badge_class': 'info',
            'priority': 2,
            'indicator_pct': 75,
            'indicator_label': 'Sleep Health: Moderate',
            'description': f'Your sleep duration ({sleep} hrs) is moderate. Small adjustments to your sleep schedule can help reach optimal restorative levels.'
        })
    else:
        needs.append({
            'id': 'sleep',
            'category': 'Sleep Improvement',
            'title': 'Healthy Sleep Pattern',
            'tag': 'Sleep Hygiene',
            'icon': sleep_svg,
            'badge_text': '✅ Good Status',
            'badge_class': 'success',
            'priority': 1,
            'indicator_pct': 95,
            'indicator_label': 'Sleep Health: Healthy',
            'description': f'Great sleep habits! Averaging {sleep} hours/night serves as a strong natural defense against workplace stress and mental burnout.'
        })

    # 2. STRESS MANAGEMENT
    stress = float(input_dict.get('stress_level', 5))
    work_interfere = input_dict.get('work_interfere', 'Sometimes')
    stress_svg = '''<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg>'''

    if stress >= 8 or work_interfere == 'Often':
        needs.append({
            'id': 'stress',
            'category': 'Stress Management',
            'title': 'Stress Management Needed',
            'tag': 'Stress Control',
            'icon': stress_svg,
            'badge_text': '🔴 High Need',
            'badge_class': 'danger',
            'priority': 4,
            'indicator_pct': 90,
            'indicator_label': 'Stress Level: High',
            'description': f'Your reported stress level ({int(stress)}/10) is high. Consider active stress-management strategies, work boundaries, and 10-minute micro-breaks.'
        })
    elif stress >= 6 or work_interfere == 'Sometimes':
        needs.append({
            'id': 'stress',
            'category': 'Stress Management',
            'title': 'Stress Regulation Advised',
            'tag': 'Stress Control',
            'icon': stress_svg,
            'badge_text': '⚠️ Needs Attention',
            'badge_class': 'warning',
            'priority': 3,
            'indicator_pct': 65,
            'indicator_label': 'Stress Level: Elevated',
            'description': f'Elevated stress level ({int(stress)}/10) detected. Incorporating structured relaxation and breathing exercises will help prevent burnout.'
        })
    elif stress in [4, 5]:
        needs.append({
            'id': 'stress',
            'category': 'Stress Management',
            'title': 'Moderate Stress Level',
            'tag': 'Stress Control',
            'icon': stress_svg,
            'badge_text': '🟡 Moderate',
            'badge_class': 'info',
            'priority': 2,
            'indicator_pct': 45,
            'indicator_label': 'Stress Level: Moderate',
            'description': f'Your stress level ({int(stress)}/10) is within a manageable range. Continue monitoring workload demands to maintain balance.'
        })
    else:
        needs.append({
            'id': 'stress',
            'category': 'Stress Management',
            'title': 'Stress Level Looks Good',
            'tag': 'Stress Control',
            'icon': stress_svg,
            'badge_text': '✅ Good Status',
            'badge_class': 'success',
            'priority': 1,
            'indicator_pct': 20,
            'indicator_label': 'Stress Level: Low',
            'description': f'Your stress level ({int(stress)}/10) is low and well controlled. Continue maintaining your existing positive habits.'
        })

    # 3. PHYSICAL ACTIVITY
    activity = input_dict.get('physical_activity', 'Moderate')
    act_svg = '''<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 20V10M12 20V4M6 20v-6"></path></svg>'''

    if activity == 'Low':
        needs.append({
            'id': 'activity',
            'category': 'Physical Activity',
            'title': 'Physical Activity Needs Improvement',
            'tag': 'Active Lifestyle',
            'icon': act_svg,
            'badge_text': '⚠️ Needs Attention',
            'badge_class': 'warning',
            'priority': 3,
            'indicator_pct': 30,
            'indicator_label': 'Activity Level: Low',
            'description': 'Physical activity is low (0-1 days/wk). Adding 20–30 minutes of regular exercise or daily walking significantly lowers stress hormones.'
        })
    elif activity == 'Moderate':
        needs.append({
            'id': 'activity',
            'category': 'Physical Activity',
            'title': 'Moderate Activity Level',
            'tag': 'Active Lifestyle',
            'icon': act_svg,
            'badge_text': '🟡 Moderate',
            'badge_class': 'info',
            'priority': 2,
            'indicator_pct': 65,
            'indicator_label': 'Activity Level: Moderate',
            'description': 'Moderate activity level (2-3 days/wk). Incremental increases in active movement will further enhance daily stamina and mood.'
        })
    else:
        needs.append({
            'id': 'activity',
            'category': 'Physical Activity',
            'title': 'Good Activity Level',
            'tag': 'Active Lifestyle',
            'icon': act_svg,
            'badge_text': '✅ Good Status',
            'badge_class': 'success',
            'priority': 1,
            'indicator_pct': 95,
            'indicator_label': 'Activity Level: Active',
            'description': 'Active physical routine (4+ days/wk)! Regular exercise plays a vital role in maintaining mood regulation and physical resilience.'
        })

    # 4. WORKPLACE & WORK-LIFE BALANCE
    leave = input_dict.get('leave', 'Somewhat easy')
    remote = input_dict.get('remote_work', 'No')
    work_svg = '''<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"></path><rect x="2" y="7" width="20" height="14" rx="2" ry="2"></rect></svg>'''

    if work_interfere == 'Often' or (remote == 'Yes' and leave in ['Very difficult', 'Somewhat difficult']):
        needs.append({
            'id': 'work_life',
            'category': 'Workplace & Work-Life',
            'title': 'Workplace Support Needed',
            'tag': 'Work-Life Balance',
            'icon': work_svg,
            'badge_text': '🔴 High Need',
            'badge_class': 'danger',
            'priority': 4,
            'indicator_pct': 85,
            'indicator_label': 'Work Balance: Strained',
            'description': 'Work-related difficulties may be affecting your wellbeing. Consider discussing workload boundaries or exploring flexible working arrangements.'
        })
    elif work_interfere == 'Sometimes' or leave in ['Somewhat difficult', "Don't know"]:
        needs.append({
            'id': 'work_life',
            'category': 'Workplace & Work-Life',
            'title': 'Workplace Boundaries Advised',
            'tag': 'Work-Life Balance',
            'icon': work_svg,
            'badge_text': '⚠️ Needs Attention',
            'badge_class': 'warning',
            'priority': 3,
            'indicator_pct': 60,
            'indicator_label': 'Work Balance: Vulnerable',
            'description': 'Work demands occasionally interfere with rest. Setting clear off-hour boundaries helps decoupling work from personal space.'
        })
    else:
        needs.append({
            'id': 'work_life',
            'category': 'Workplace & Work-Life',
            'title': 'Workplace Balance Looks Good',
            'tag': 'Work-Life Balance',
            'icon': work_svg,
            'badge_text': '✅ Good Status',
            'badge_class': 'success',
            'priority': 1,
            'indicator_pct': 90,
            'indicator_label': 'Work Balance: Healthy',
            'description': 'Your workplace environment and work-life balance appear manageable and supportive.'
        })

    # 5. MENTAL HEALTH SUPPORT OPTIONS
    care = input_dict.get('care_options', 'Yes')
    fam = input_dict.get('family_history', 'No')
    seek = input_dict.get('seek_help', 'No')
    mh_svg = '''<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l8.72-8.72 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"></path></svg>'''

    if care == 'No' or (fam == 'Yes' and seek == 'No'):
        needs.append({
            'id': 'mental_support',
            'category': 'Mental Health Care Options',
            'title': 'Support Options Needed',
            'tag': 'Care & Therapy',
            'icon': mh_svg,
            'badge_text': '⚠️ Needs Attention',
            'badge_class': 'warning',
            'priority': 3,
            'indicator_pct': 35,
            'indicator_label': 'Support Access: Limited',
            'description': 'Consider learning about available mental-health support options, professional counseling, and local telehealth services.'
        })
    elif care in ['Not sure', "Don't know"]:
        needs.append({
            'id': 'mental_support',
            'category': 'Mental Health Care Options',
            'title': 'Explore Available Support Options',
            'tag': 'Care & Therapy',
            'icon': mh_svg,
            'badge_text': '🟡 Moderate',
            'badge_class': 'info',
            'priority': 2,
            'indicator_pct': 60,
            'indicator_label': 'Support Access: Unclear',
            'description': 'Inquire about available therapy options or healthcare providers so care is accessible whenever extra support is needed.'
        })
    else:
        needs.append({
            'id': 'mental_support',
            'category': 'Mental Health Care Options',
            'title': 'Mental Health Support Access Known',
            'tag': 'Care & Therapy',
            'icon': mh_svg,
            'badge_text': '✅ Good Status',
            'badge_class': 'success',
            'priority': 1,
            'indicator_pct': 90,
            'indicator_label': 'Support Access: Known',
            'description': 'You are aware of mental-health support options and open to seeking professional care when beneficial.'
        })

    # 6. SOCIAL / FAMILY SUPPORT
    fam = input_dict.get('family_history', 'No')
    obs = input_dict.get('obs_consequence', 'No')
    anonymity = input_dict.get('anonymity', 'Yes')
    soc_svg = '''<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"></path><circle cx="9" cy="7" r="4"></circle><path d="M23 21v-2a4 4 0 0 0-3-3.87"></path><path d="M16 3.13a4 4 0 0 1 0 7.75"></path></svg>'''

    if obs == 'Yes' or (fam == 'Yes' and anonymity in ['No', "Don't know"]):
        needs.append({
            'id': 'social_support',
            'category': 'Social / Family Support',
            'title': 'Consider Building a Strong Support Network',
            'tag': 'Peer & Family Network',
            'icon': soc_svg,
            'badge_text': '⚠️ Needs Attention',
            'badge_class': 'warning',
            'priority': 3,
            'indicator_pct': 40,
            'indicator_label': 'Support Network: Vulnerable',
            'description': 'Stigma concerns or family vulnerability detected. Building a strong network of trusted friends, family, or support circles offers valuable emotional safety.'
        })
    elif anonymity in ['No', "Don't know"]:
        needs.append({
            'id': 'social_support',
            'category': 'Social / Family Support',
            'title': 'Enhance Social & Family Connections',
            'tag': 'Peer & Family Network',
            'icon': soc_svg,
            'badge_text': '🟡 Moderate',
            'badge_class': 'info',
            'priority': 2,
            'indicator_pct': 65,
            'indicator_label': 'Support Network: Moderate',
            'description': 'Maintaining open communication with loved ones and supportive colleagues helps buffer against cumulative workplace stress.'
        })
    else:
        needs.append({
            'id': 'social_support',
            'category': 'Social / Family Support',
            'title': 'Existing Support Factors Look Positive',
            'tag': 'Peer & Family Network',
            'icon': soc_svg,
            'badge_text': '✅ Good Status',
            'badge_class': 'success',
            'priority': 1,
            'indicator_pct': 90,
            'indicator_label': 'Support Network: Strong',
            'description': 'Your social and family support environment appears positive, providing an essential psychological safety net.'
        })

    # Sort needs by priority (highest concern / attention needed at top)
    needs.sort(key=lambda x: x['priority'], reverse=True)

    needing_attention = [n for n in needs if n['priority'] >= 3]
    doing_well = [n for n in needs if n['priority'] <= 2]
    top_attention = needs[:4]

    return {
        'all': needs,
        'needing_attention': needing_attention,
        'doing_well': doing_well,
        'top_attention': top_attention,
        'attention_count': len(needing_attention),
        'doing_well_count': len(doing_well)
    }

@app.route('/')
def index():
    stats = get_dataset_stats()
    model_info = model_payload.get('metrics', {}) if model_payload else {}
    return render_template('index.html', stats=stats, model_info=model_info)

@app.route('/survey')
def survey():
    return render_template('survey.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model_payload:
        return jsonify({'error': 'Model not loaded. Please train model first.'}), 500
    
    try:
        data = request.form.to_dict()
        
        # Parse inputs with robust fallback defaults
        user_name = data.get('name', 'Anonymous').strip()
        if not user_name:
            user_name = 'Anonymous'
            
        age = float(data.get('Age', 28))
        gender = data.get('Gender', 'Male')
        family_history = data.get('family_history', 'No')
        work_interfere = data.get('work_interfere', 'Sometimes')
        no_employees = data.get('no_employees', '26-100')
        remote_work = data.get('remote_work', 'No')
        tech_company = data.get('tech_company', 'Yes')
        benefits = data.get('benefits', 'Yes')
        care_options = data.get('care_options', 'Yes')
        wellness_program = data.get('wellness_program', 'No')
        seek_help = data.get('seek_help', 'No')
        anonymity = data.get('anonymity', 'Yes')
        leave = data.get('leave', 'Somewhat easy')
        mental_vs_physical = data.get('mental_vs_physical', 'Don\'t know')
        obs_consequence = data.get('obs_consequence', 'No')
        sleep_hours = float(data.get('sleep_hours', 7.0))
        stress_level = float(data.get('stress_level', 5))
        physical_activity = data.get('physical_activity', 'Moderate')

        input_dict = {
            'name': user_name,
            'Age': age,
            'Gender': gender,
            'family_history': family_history,
            'work_interfere': work_interfere,
            'no_employees': no_employees,
            'remote_work': remote_work,
            'tech_company': tech_company,
            'benefits': benefits,
            'care_options': care_options,
            'wellness_program': wellness_program,
            'seek_help': seek_help,
            'anonymity': anonymity,
            'leave': leave,
            'mental_vs_physical': mental_vs_physical,
            'obs_consequence': obs_consequence,
            'sleep_hours': sleep_hours,
            'stress_level': stress_level,
            'physical_activity': physical_activity
        }

        # Build DataFrame for prediction (Exclude name from ML feature columns)
        input_df = pd.DataFrame([input_dict])
        
        encoders = model_payload['encoders']
        scaler = model_payload['scaler']
        model = model_payload['model']
        feature_cols = model_payload['feature_cols']

        # Encode categorical variables
        for col, le in encoders.items():
            if col in input_df.columns:
                val = str(input_df[col].iloc[0])
                if val in le.classes_:
                    input_df[col] = le.transform([val])[0]
                else:
                    input_df[col] = 0

        # Scale features & predict (feature_cols does NOT include 'name')
        X_scaled = scaler.transform(input_df[feature_cols])
        prediction = model.predict(X_scaled)[0]
        probabilities = model.predict_proba(X_scaled)[0]
        
        risk_percentage = round(probabilities[1] * 100, 1)

        # Classify Risk Level & Guidance
        if risk_percentage >= 70:
            risk_level = 'High Risk'
            risk_badge = 'danger'
            summary = 'Your survey response indicates significant mental health stress factors. Professional guidance is strongly recommended.'
        elif risk_percentage >= 40:
            risk_level = 'Moderate Risk'
            risk_badge = 'warning'
            summary = 'Your assessment shows elevated stress and potential work-life impact. Consider proactive self-care and workplace support options.'
        else:
            risk_level = 'Low Risk'
            risk_badge = 'success'
            summary = 'Your mental health indicators appear stable. Continue maintaining healthy work-life balance and sleep hygiene.'

        recommendations = []
        if stress_level >= 7:
            recommendations.append("Implement structured mindfulness sessions or regular 10-minute micro-breaks during work.")
        if sleep_hours < 6.5:
            recommendations.append("Prioritize sleep hygiene: target 7.5 to 8 hours by reducing evening screen exposure.")
        if work_interfere in ['Often', 'Sometimes']:
            recommendations.append("Discuss workload boundaries with your manager or utilize Employee Assistance Programs (EAP).")
        if physical_activity == 'Low':
            recommendations.append("Incorporate 25 minutes of moderate physical exercise or walking 4-5 times a week.")
        if family_history == 'Yes':
            recommendations.append("Keep periodic wellness check-ins with a therapist or mental health professional.")
        if remote_work == 'Yes':
            recommendations.append("Establish clear work-from-home boundaries to decouple work tasks from personal rest spaces.")
        if benefits == 'No' or benefits == "Don't know":
            recommendations.append("Explore external community mental health resources and online wellness platforms.")
        
        if not recommendations:
            recommendations.append("Maintain existing positive habits: stay hydrated, stay active, and foster social connections.")

        factor_contributions = calculate_factor_contributions(input_dict, risk_percentage)
        top_feature_importances = model_payload.get('metrics', {}).get('feature_importance', [])[:8]
        wellness_needs = generate_personalized_wellness_needs(input_dict, risk_percentage)

        result_data = {
            'risk_percentage': risk_percentage,
            'risk_level': risk_level,
            'risk_badge': risk_badge,
            'summary': summary,
            'prediction': int(prediction),
            'user_input': input_dict,
            'recommendations': recommendations,
            'factor_contributions': factor_contributions,
            'top_feature_importances': top_feature_importances,
            'wellness_needs': wellness_needs
        }

        session['result_data'] = result_data

        return render_template('result.html', result=result_data)

    except Exception as e:
        print("Error during prediction:", str(e))
        return jsonify({'error': str(e)}), 400

@app.route('/result')
def result_page():
    if 'result_data' in session:
        return render_template('result.html', result=session['result_data'])

    # Sample default result preview for direct visit if session is empty
    sample_input = {
        'name': 'John Doe',
        'Age': 28,
        'Gender': 'Male',
        'family_history': 'Yes',
        'work_interfere': 'Sometimes',
        'remote_work': 'No',
        'stress_level': 6.0,
        'sleep_hours': 6.5,
        'physical_activity': 'Moderate',
        'care_options': 'Yes',
        'benefits': 'Yes'
    }
    factor_contributions = calculate_factor_contributions(sample_input, 48.5)
    top_feature_importances = model_payload.get('metrics', {}).get('feature_importance', [])[:8] if model_payload else []
    wellness_needs = generate_personalized_wellness_needs(sample_input, 48.5)

    default_result = {
        'risk_percentage': 48.5,
        'risk_level': 'Moderate Risk',
        'risk_badge': 'warning',
        'summary': 'Sample assessment preview. Complete the mental health assessment survey to receive your real-time evaluation.',
        'prediction': 1,
        'user_input': sample_input,
        'recommendations': [
            "Prioritize sleep hygiene: target 7.5 to 8 hours by reducing evening screen exposure.",
            "Discuss workload boundaries with your manager or utilize Employee Assistance Programs (EAP).",
            "Keep periodic wellness check-ins with a therapist or mental health professional."
        ],
        'factor_contributions': factor_contributions,
        'top_feature_importances': top_feature_importances,
        'wellness_needs': wellness_needs
    }
    return render_template('result.html', result=default_result)

@app.route('/wellness-insights')
def wellness_insights():
    if 'result_data' in session:
        result_data = session['result_data']
    else:
        # Fallback default sample result preview if user navigates directly
        sample_input = {
            'name': 'John Doe',
            'Age': 28,
            'Gender': 'Male',
            'family_history': 'Yes',
            'work_interfere': 'Sometimes',
            'remote_work': 'No',
            'stress_level': 6.0,
            'sleep_hours': 6.5,
            'physical_activity': 'Moderate',
            'care_options': 'Yes',
            'benefits': 'Yes'
        }
        factor_contributions = calculate_factor_contributions(sample_input, 48.5)
        top_feature_importances = model_payload.get('metrics', {}).get('feature_importance', [])[:8] if model_payload else []
        wellness_needs = generate_personalized_wellness_needs(sample_input, 48.5)

        result_data = {
            'risk_percentage': 48.5,
            'risk_level': 'Moderate Risk',
            'risk_badge': 'warning',
            'summary': 'Sample wellness insights evaluation. Complete the assessment survey to view your real-time evaluation.',
            'prediction': 1,
            'user_input': sample_input,
            'recommendations': [
                "Prioritize sleep hygiene: target 7.5 to 8 hours by reducing evening screen exposure.",
                "Discuss workload boundaries with your manager or utilize Employee Assistance Programs (EAP)."
            ],
            'factor_contributions': factor_contributions,
            'top_feature_importances': top_feature_importances,
            'wellness_needs': wellness_needs
        }
    return render_template('wellness_insights.html', result=result_data)

@app.route('/analysis')
def analysis():
    stats = get_dataset_stats()
    return render_template('analysis.html', stats=stats)

@app.route('/model-performance')
@app.route('/about')
def about():
    model_metrics = model_payload.get('metrics', {}) if model_payload else {}
    comparison_metrics = model_payload.get('comparison_metrics', {}) if model_payload else {}
    return render_template('about.html', metrics=model_metrics, comparison_metrics=comparison_metrics)

@app.route('/api/stats')
@app.route('/api/analytics')
def api_analytics():
    if not os.path.exists(DATASET_PATH):
        return jsonify({'error': 'Dataset not found'}), 404
        
    df = pd.read_csv(DATASET_PATH)

    # Apply dynamic filters
    gender_filter = request.args.get('gender', 'All')
    age_filter = request.args.get('age_group', 'All')
    remote_filter = request.args.get('remote_work', 'All')
    stress_filter = request.args.get('stress_level', 'All')
    activity_filter = request.args.get('physical_activity', 'All')
    family_filter = request.args.get('family_history', 'All')

    if gender_filter != 'All':
        df = df[df['Gender'] == gender_filter]
    
    if age_filter != 'All':
        if age_filter == '18-25':
            df = df[(df['Age'] >= 18) & (df['Age'] <= 25)]
        elif age_filter == '26-35':
            df = df[(df['Age'] >= 26) & (df['Age'] <= 35)]
        elif age_filter == '36-45':
            df = df[(df['Age'] >= 36) & (df['Age'] <= 45)]
        elif age_filter == '46+':
            df = df[df['Age'] >= 46]

    if remote_filter != 'All':
        df = df[df['remote_work'] == remote_filter]

    if stress_filter != 'All':
        if stress_filter == 'Low (1-3)':
            df = df[df['stress_level'] <= 3]
        elif stress_filter == 'Moderate (4-6)':
            df = df[(df['stress_level'] >= 4) & (df['stress_level'] <= 6)]
        elif stress_filter == 'High (7-10)':
            df = df[df['stress_level'] >= 7]

    if activity_filter != 'All':
        df = df[df['physical_activity'] == activity_filter]

    if family_filter != 'All':
        df = df[df['family_history'] == family_filter]

    total_count = len(df)

    if total_count == 0:
        return jsonify({
            'summary': {
                'total_count': 0,
                'high_risk_pct': 0.0,
                'moderate_risk_pct': 0.0,
                'low_risk_pct': 0.0,
                'avg_stress': 0.0,
                'avg_sleep': 0.0,
                'avg_risk_score': 0.0
            },
            'gender': {'labels': [], 'pct': []},
            'age_groups': {'labels': [], 'pct': []},
            'family_history': {},
            'remote_work': {},
            'stress': {'labels': [], 'pct': []},
            'sleep': {'labels': [], 'pct': []},
            'physical_activity': {},
            'work_interfere': {},
            'benefits': {},
            'stress_sleep': []
        })

    high_risk_count = int((df['treatment'] == 1).sum())
    high_risk_pct = round((high_risk_count / total_count) * 100, 1)
    mod_risk_count = int(((df['stress_level'] >= 5) & (df['stress_level'] <= 7) & (df['treatment'] == 0)).sum())
    mod_risk_pct = round((mod_risk_count / total_count) * 100, 1)
    low_risk_pct = round(100.0 - high_risk_pct - mod_risk_pct, 1)
    if low_risk_pct < 0: low_risk_pct = 0.0

    avg_stress = round(df['stress_level'].mean(), 1)
    avg_sleep = round(df['sleep_hours'].mean(), 1)
    avg_risk_score = round(high_risk_pct, 1)

    # 1. Gender vs Mental Health Risk
    gender_chart = df.groupby('Gender')['treatment'].agg(['count', 'mean']).reset_index()
    gender_chart['pct'] = (gender_chart['mean'] * 100).round(1)

    # 2. Age Group vs Risk
    df['age_group'] = pd.cut(df['Age'], bins=[17, 25, 35, 45, 100], labels=['18-25', '26-35', '36-45', '46+'])
    age_chart = df.groupby('age_group', observed=False)['treatment'].agg(['count', 'mean']).reset_index()
    age_chart['pct'] = (age_chart['mean'] * 100).round(1)

    # 3. Family History Risk Comparison
    fam_chart = (df.groupby('family_history')['treatment'].mean() * 100).round(1).to_dict()

    # 4. Remote Work Comparison
    remote_chart = (df.groupby('remote_work')['treatment'].mean() * 100).round(1).to_dict()

    # 5. Stress Level vs Treatment
    stress_chart = df.groupby('stress_level')['treatment'].agg(['count', 'mean']).reset_index()
    stress_chart['pct'] = (stress_chart['mean'] * 100).round(1)

    # 6. Sleep Hours vs Risk
    df['sleep_bin'] = pd.cut(df['sleep_hours'], bins=[0, 5.5, 7.0, 8.5, 24], labels=['<5.5 hrs', '5.5-7.0 hrs', '7.0-8.5 hrs', '8.5+ hrs'])
    sleep_chart = df.groupby('sleep_bin', observed=False)['treatment'].agg(['count', 'mean']).reset_index()
    sleep_chart['pct'] = (sleep_chart['mean'] * 100).round(1)

    # 7. Physical Activity vs Risk
    act_chart = (df.groupby('physical_activity')['treatment'].mean() * 100).round(1).to_dict()

    # 8. Work Interference breakdown
    work_interfere_chart = df['work_interfere'].value_counts().to_dict()

    # 9. Mental Health Benefits vs Risk
    benefits_chart = (df.groupby('benefits')['treatment'].mean() * 100).round(1).to_dict()

    # 10. Stress vs Sleep Correlation
    stress_sleep = []
    sample_df = df.sample(min(150, len(df)), random_state=42)
    for _, row in sample_df.iterrows():
        stress_sleep.append({
            'x': float(row['sleep_hours']),
            'y': int(row['stress_level']),
            'treatment': int(row['treatment'])
        })

    return jsonify({
        'summary': {
            'total_count': total_count,
            'high_risk_pct': high_risk_pct,
            'moderate_risk_pct': mod_risk_pct,
            'low_risk_pct': low_risk_pct,
            'avg_stress': avg_stress,
            'avg_sleep': avg_sleep,
            'avg_risk_score': avg_risk_score
        },
        'gender': {
            'labels': gender_chart['Gender'].tolist(),
            'pct': gender_chart['pct'].tolist()
        },
        'age_groups': {
            'labels': age_chart['age_group'].astype(str).tolist(),
            'pct': age_chart['pct'].tolist()
        },
        'family_history': fam_chart,
        'remote_work': remote_chart,
        'stress': {
            'labels': stress_chart['stress_level'].tolist(),
            'pct': stress_chart['pct'].tolist()
        },
        'sleep': {
            'labels': sleep_chart['sleep_bin'].astype(str).tolist(),
            'pct': sleep_chart['pct'].tolist()
        },
        'physical_activity': act_chart,
        'work_interfere': work_interfere_chart,
        'benefits': benefits_chart,
        'stress_sleep': stress_sleep
    })

@app.route('/download-pdf', methods=['GET', 'POST'])
def download_pdf():
    try:
        # Get parameters from query string or form data
        if request.method == 'POST':
            data = request.form.to_dict()
        else:
            data = request.args.to_dict()

        session_input = session.get('result_data', {}).get('user_input', {})

        user_name = data.get('name') or data.get('user_name') or session_input.get('name', 'Anonymous')
        if not str(user_name).strip():
            user_name = 'Anonymous'
        
        age = data.get('Age') or data.get('age') or session_input.get('Age', '28')

        risk_pct = float(data.get('risk_percentage', session.get('result_data', {}).get('risk_percentage', 48.5)))
        risk_level = data.get('risk_level', session.get('result_data', {}).get('risk_level', 'Moderate Risk'))
        summary = data.get('summary', session.get('result_data', {}).get('summary', 'Personalized mental health risk evaluation based on survey inputs.'))
        
        stress_level = data.get('stress_level', session_input.get('stress_level', '6'))
        sleep_hours = data.get('sleep_hours', session_input.get('sleep_hours', '6.5'))
        work_interfere = data.get('work_interfere', session_input.get('work_interfere', 'Sometimes'))
        family_history = data.get('family_history', session_input.get('family_history', 'Yes'))
        remote_work = data.get('remote_work', session_input.get('remote_work', 'No'))
        physical_activity = data.get('physical_activity', session_input.get('physical_activity', 'Moderate'))
        care_options = data.get('care_options', session_input.get('care_options', 'Yes'))
        benefits = data.get('benefits', session_input.get('benefits', 'Yes'))

        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
        story = []

        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            'TitleStyle',
            parent=styles['Heading1'],
            fontSize=20,
            leading=24,
            textColor=colors.HexColor('#10b981'),
            fontName='Helvetica-Bold',
            spaceAfter=4
        )

        meta_info_style = ParagraphStyle(
            'MetaInfoStyle',
            parent=styles['Normal'],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#334155'),
            fontName='Helvetica',
            spaceAfter=10
        )

        section_heading = ParagraphStyle(
            'SectionHeading',
            parent=styles['Heading2'],
            fontSize=12,
            leading=15,
            textColor=colors.HexColor('#1e293b'),
            fontName='Helvetica-Bold',
            spaceBefore=10,
            spaceAfter=5
        )

        body_style = ParagraphStyle(
            'BodyStyle',
            parent=styles['Normal'],
            fontSize=9,
            leading=13,
            textColor=colors.HexColor('#334155'),
            fontName='Helvetica'
        )

        disclaimer_style = ParagraphStyle(
            'DisclaimerStyle',
            parent=styles['Normal'],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor('#64748b'),
            fontName='Helvetica-Oblique'
        )

        # Header
        story.append(Paragraph("MindPulse – Mental Health Assessment Report", title_style))
        now_str = datetime.datetime.now().strftime("%B %d, %Y - %H:%M %p")
        
        # User Metadata Header (Name, Age, Assessment Date)
        meta_html = f"<b>Name:</b> {user_name} &nbsp;&nbsp;|&nbsp;&nbsp; <b>Age:</b> {age} Years &nbsp;&nbsp;|&nbsp;&nbsp; <b>Assessment Date:</b> {now_str}"
        story.append(Paragraph(meta_html, meta_info_style))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#cbd5e1'), spaceAfter=10))

        # Risk Summary Box
        risk_color = '#ef4444' if risk_pct >= 70 else ('#f59e0b' if risk_pct >= 40 else '#10b981')
        summary_table_data = [
            [
                Paragraph(f"<b>Overall Risk Index:</b> <font color='{risk_color}' size='15'><b>{risk_pct}%</b></font>", body_style),
                Paragraph(f"<b>Risk Status:</b> <font color='{risk_color}'><b>{risk_level}</b></font>", body_style)
            ],
            [
                Paragraph(f"<b>AI Executive Summary:</b> {summary}", body_style),
                ""
            ]
        ]
        t_summary = Table(summary_table_data, colWidths=[270, 270])
        t_summary.setStyle(TableStyle([
            ('SPAN', (0, 1), (1, 1)),
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
            ('PADDING', (0, 0), (-1, -1), 8),
            ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#e2e8f0')),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ]))
        story.append(t_summary)
        story.append(Spacer(1, 10))

        # Personalized Wellness Needs in PDF
        input_dict_for_wellness = {
            'name': user_name,
            'Age': age,
            'stress_level': float(stress_level),
            'sleep_hours': float(sleep_hours),
            'work_interfere': work_interfere,
            'family_history': family_history,
            'remote_work': remote_work,
            'physical_activity': physical_activity,
            'care_options': care_options,
            'benefits': benefits
        }
        wellness_needs_data = generate_personalized_wellness_needs(input_dict_for_wellness, risk_pct)

        story.append(Paragraph("Personalized Wellness Needs Analysis", section_heading))
        wellness_table_data = [
            [Paragraph("<b>Category / Needs Area</b>", body_style), Paragraph("<b>Priority Status</b>", body_style), Paragraph("<b>AI Insight & Action Guidance</b>", body_style)]
        ]
        for item in wellness_needs_data['all']:
            status_color = '#ef4444' if item['badge_class'] == 'danger' else ('#f59e0b' if item['badge_class'] == 'warning' else ('#06b6d4' if item['badge_class'] == 'info' else '#10b981'))
            wellness_table_data.append([
                Paragraph(f"<b>{item['title']}</b><br/><font color='#64748b' size='7.5'>{item['category']}</font>", body_style),
                Paragraph(f"<font color='{status_color}'><b>{item['badge_text']}</b></font>", body_style),
                Paragraph(item['description'], body_style)
            ])
        
        t_wellness = Table(wellness_table_data, colWidths=[150, 110, 280])
        t_wellness.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#d1fae5')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
            ('PADDING', (0, 0), (-1, -1), 5),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        story.append(t_wellness)
        story.append(Spacer(1, 10))

        # Key Contributing Factors
        story.append(Paragraph("Key Risk Contribution Factors", section_heading))
        factor_rows = [
            [Paragraph("<b>Factor</b>", body_style), Paragraph("<b>Observed Value</b>", body_style), Paragraph("<b>Contribution Level</b>", body_style)]
        ]
        if float(stress_level) >= 7:
            factor_rows.append([Paragraph("High Stress Level", body_style), Paragraph(f"{stress_level}/10", body_style), Paragraph("<font color='#ef4444'>High Risk Impact</font>", body_style)])
        if float(sleep_hours) < 6.5:
            factor_rows.append([Paragraph("Short Sleep Duration", body_style), Paragraph(f"{sleep_hours} hrs", body_style), Paragraph("<font color='#ef4444'>High Risk Impact</font>", body_style)])
        if work_interfere in ['Often', 'Sometimes']:
            factor_rows.append([Paragraph("Work Interference", body_style), Paragraph(str(work_interfere), body_style), Paragraph("<font color='#f59e0b'>Elevated Risk Impact</font>", body_style)])
        if family_history == 'Yes':
            factor_rows.append([Paragraph("Family History", body_style), Paragraph("Yes", body_style), Paragraph("<font color='#f59e0b'>Genetic Risk Factor</font>", body_style)])
        if len(factor_rows) == 1:
            factor_rows.append([Paragraph("Overall Stable Factors", body_style), Paragraph("Normal Range", body_style), Paragraph("<font color='#10b981'>Low Risk Impact</font>", body_style)])

        t_factors = Table(factor_rows, colWidths=[180, 160, 200])
        t_factors.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f1f5f9')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
            ('PADDING', (0, 0), (-1, -1), 5),
        ]))
        story.append(t_factors)
        story.append(Spacer(1, 10))

        # Recommendations
        story.append(Paragraph("Personalized Recommendations", section_heading))
        recs = []
        if float(stress_level) >= 7:
            recs.append("• Implement structured mindfulness sessions or regular 10-minute micro-breaks during work.")
        if float(sleep_hours) < 6.5:
            recs.append("• Prioritize sleep hygiene: target 7.5 to 8 hours by reducing evening screen exposure.")
        if work_interfere in ['Often', 'Sometimes']:
            recs.append("• Discuss workload boundaries with your manager or utilize Employee Assistance Programs (EAP).")
        if physical_activity == 'Low':
            recs.append("• Incorporate 25 minutes of moderate physical exercise or walking 4-5 times a week.")
        if not recs:
            recs.append("• Maintain existing positive habits: stay hydrated, stay active, and foster social connections.")

        for r in recs:
            story.append(Paragraph(r, body_style))
            story.append(Spacer(1, 3))

        story.append(Spacer(1, 8))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e2e8f0'), spaceAfter=8))

        # Disclaimer
        disclaimer_text = (
            "<b>Important Educational Disclaimer:</b> This MindPulse report is generated strictly for educational "
            "and self-awareness purposes using machine learning statistical patterns. It is NOT a clinical medical "
            "diagnosis or psychiatric evaluation. If you are experiencing mental distress, please consult a qualified "
            "healthcare professional or contact emergency mental health helplines."
        )
        story.append(Paragraph(disclaimer_text, disclaimer_style))

        doc.build(story)
        buffer.seek(0)
        
        safe_filename = "".join([c for c in str(user_name) if c.isalnum() or c in [' ', '_']]).rstrip().replace(' ', '_')
        if not safe_filename:
            safe_filename = "Anonymous"

        return send_file(
            buffer,
            as_attachment=True,
            download_name=f'MindPulse_Report_{safe_filename}.pdf',
            mimetype='application/pdf'
        )

    except Exception as e:
        print("Error generating PDF:", str(e))
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting Mental Health Survey Flask Web App on port {port}...")
    app.run(host='0.0.0.0', port=port, debug=False)
