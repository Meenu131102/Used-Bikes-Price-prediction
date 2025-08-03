#lets import libraries
import pandas as pd 

from sklearn.linear_model import LinearRegression
import pickle
dataframe = pd.read_csv("Used_Bikes.csv")

#lets select required features
cdf = dataframe[['kms_driven','age','power','price']]


#lets define training data and predictor variables
#use all datas for training(train-test-split not used here)
X = cdf.iloc[:,:3]
Y = cdf.iloc[:,-1]

#creating instance of LinearRegression
regression  = LinearRegression()

#training the model
regression.fit(X,Y)

#saving the model to correct directory
pickle.dump(regression,open('model.pkl','wb'))

'''#loading the model
model = pickle.load(open('model.pkl','rb'))
print(model.predict([[17654,3,110]]))
'''


