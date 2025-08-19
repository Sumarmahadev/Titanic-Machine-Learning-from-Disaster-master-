from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model
model_filename = 'model.pkl'
with open(model_filename, 'rb') as file:
    model = pickle.load(file)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Retrieve data from the form
        pclass = int(request.form['pclass'])
        sex = int(request.form['sex'])
        age = float(request.form['age'])
        sibsp = int(request.form['sibsp'])
        parch = int(request.form['parch'])
        fare = float(request.form['fare'])
        embarked = int(request.form['embarked'])
        
        # Prepare the input for prediction
        input_data = np.array([[pclass, sex, age, sibsp, parch, fare, embarked]])
        
        # Make prediction
        prediction = model.predict(input_data)
        
        # Determine result
        result = 'Passenger classified as Most Likely Survived' if prediction[0] == 1 else 'Passenger classified as Most likely Not Survived'
        
        return render_template('prediction.html', result=result)
    except Exception as e:
        return render_template('prediction.html', result=f'Error: {str(e)}')

@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


@app.route('/viz')
def viz():
    return render_template('viz.html')

if __name__ == '__main__':
    app.run(debug=True)
