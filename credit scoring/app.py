import os
import sys
import pandas as pd
# pyrefly: ignore [missing-import]
from flask import Flask, request, jsonify, send_from_directory

# Ensure src directory is accessible
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from src.predict import predict_customer_creditworthiness

app = Flask(__name__, static_folder='static', static_url_path='')

@app.route('/')
def index():
    """Serves the Single Page Application frontend."""
    return app.send_static_file('index.html')

@app.route('/reports/<path:filename>')
def serve_reports(filename):
    """Serves metric charts and figures from reports/ directory."""
    return send_from_directory('reports', filename)

@app.route('/api/predict', methods=['POST'])
def predict():
    """Endpoint to run creditworthiness prediction on applicant profile data."""
    data = request.json
    if not data:
        return jsonify({'error': 'No input data provided'}), 400
        
    try:
        # Construct and clean input data fields (with type safety and defaults)
        applicant_data = {
            'Age': int(data.get('Age', 34)),
            'Education': str(data.get('Education', 'Bachelor')),
            'MaritalStatus': str(data.get('MaritalStatus', 'Married')),
            'EmploymentStatus': str(data.get('EmploymentStatus', 'Employed')),
            'ExperienceYears': int(data.get('ExperienceYears', 8)),
            'AnnualIncome': float(data.get('AnnualIncome', 72000.0)),
            'CreditScore': int(data.get('CreditScore', 710)),
            'DebtToIncomeRatio': float(data.get('DebtToIncomeRatio', 0.28)),
            'LoanAmount': float(data.get('LoanAmount', 120000.0)),
            'NumberOfDependents': int(data.get('NumberOfDependents', 2)),
            'HasCreditCard': 1 if data.get('HasCreditCard') in [True, 1, '1', 'Yes', 'yes'] else 0,
            'DelinquencyHistory': str(data.get('DelinquencyHistory', 'No Delinquency')),
            'HomeOwnership': str(data.get('HomeOwnership', 'Mortgage'))
        }
        
        # Call core prediction system
        response = predict_customer_creditworthiness(applicant_data)
        
        # Gather risk assessment notes
        analysis_points = []
        credit_score = applicant_data['CreditScore']
        dti = applicant_data['DebtToIncomeRatio']
        income = applicant_data['AnnualIncome']
        loan = applicant_data['LoanAmount']
        delinquency = applicant_data['DelinquencyHistory']
        employment = applicant_data['EmploymentStatus']
        
        if credit_score >= 700:
            analysis_points.append("✅ <strong>Excellent Credit Score</strong>: FICO score is in a highly secure, low-risk tier.")
        elif credit_score < 580:
            analysis_points.append("❌ <strong>High Risk Credit Score</strong>: Credit score is below prime standards, indicating potential default risk.")
            
        if dti > 0.45:
            analysis_points.append("❌ <strong>Elevated Leverage (DTI)</strong>: Debt-to-income ratio exceeds 45%. Monthly obligations are high relative to income.")
        elif dti < 0.30:
            analysis_points.append("✅ <strong>Comfortable Debt Burden</strong>: Low DTI indicates ample room in gross income to handle additional debt.")
            
        loan_income_ratio = loan / income
        if loan_income_ratio > 3.0:
            analysis_points.append(f"⚠️ <strong>High Leverage Ratio</strong>: Requested loan amount is {loan_income_ratio:.1f}x annual income, which exceeds standard limits.")
        
        if delinquency == "Frequent Delinquent":
            analysis_points.append("❌ <strong>Severe Delinquency Record</strong>: History of frequent past-due payments significantly penalizes credit rating.")
        elif delinquency == "No Delinquency":
            analysis_points.append("✅ <strong>Clean Payment History</strong>: Standard clean repayment track record.")
            
        if employment == "Unemployed":
            analysis_points.append("❌ <strong>No Active Employment</strong>: Current unemployed status poses an immediate repayment challenge.")
            
        response['AnalysisPoints'] = analysis_points
        return jsonify(response)
        
    except FileNotFoundError:
        return jsonify({'error': 'Model assets not found. Run training and evaluation pipeline first (main.py).'}), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Fetches evaluation metrics comparing models."""
    metrics_csv = os.path.join("reports", "model_comparison.csv")
    if os.path.exists(metrics_csv):
        try:
            df = pd.read_csv(metrics_csv)
            # Replace NaN or clean columns if any
            data = df.to_dict(orient='records')
            return jsonify(data)
        except Exception as e:
            return jsonify({'error': f"Failed to parse metrics: {str(e)}"}), 500
    else:
        return jsonify({'error': 'Metrics not found. Run main.py to save model comparison results.'}), 404

if __name__ == '__main__':
    print("Starting Credit Scoring Engine Web Server on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=True)
