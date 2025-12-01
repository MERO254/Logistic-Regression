import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

#sample data
x = np.array([1,2,3,4,5,6,7,8,9]).reshape(-1,1)
y = np.array([0,0,0,0,0,1,1,1,1])

#spliting data
X_train, X_test, Y_train, Y_test = train_test_split(x,y, test_size= 0.2, random_state=42)

#creating and training model
logreg = LogisticRegression()
logreg.fit(X_train,Y_train)

#predicting
predict = logreg.predict([[6]])
prob = logreg.predict_proba([[6]])

print("predict:",predict)
print("prob:",prob)

