from flask import Flask, request, render_template
import numpy as np
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Sample data for training the model
# Features: [experience, test_score, interview_score]
X = np.array([
    [1, 8, 9],
    [2, 8, 8],
    [3, 9, 9],
    [4, 9, 8],
    [5, 10, 9],
    [6, 10, 8],
    [7, 9, 7],
    [8, 8, 8],
    [9, 9, 9],
    [10, 10, 10]
])
# Target: salary
y = np.array([40000, 45000, 50000, 55000, 60000, 65000, 70000, 75000, 80000, 85000])

# Train the model
model = LinearRegression()
model.fit(X, y)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        experience = float(request.form['experience'])
        test_score = float(request.form['test_score'])
        interview_score = float(request.form['interview_score'])
        
        # Make prediction
        prediction = model.predict([[experience, test_score, interview_score]])
        
        prediction_text = f'Predicted Salary: ${prediction[0]:,.2f}'
    except ValueError:
        prediction_text = 'Invalid input. Please enter numeric values.'
    
    return render_template('index.html', prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
