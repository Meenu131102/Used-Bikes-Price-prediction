from flask import Flask,render_template,request,jsonify
import pickle
import numpy as np

#initializing the flask app 

app=Flask('__name__',template_folder='template')
model=pickle.load(open('model.pkl','rb'))

#default page of our web-app
@app.route('/')
def home():
    return render_template('index.html')

#for predict predict button
@app.route('/predict',methods=['POST'])
def predict():
    '''
    For rendering results on HTML GUI
    '''
    int_features = [float(x) for x in request.form.values()]
    final_features = [np.array(int_features)]
    prediction = model.predict(final_features)

    output = round(prediction[0],2)

    return render_template('index.html',prediction_text='Price of the vehicle is: {}'.format(output))

if __name__ == "__main__":
    app.run(debug=True)