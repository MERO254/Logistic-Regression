import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

data = {
    "product":["a","b","c","d","e","f","g","h"],
    "price":[100,200,300,400,500,600,700,800],
    "rating": [1,4,5,3,4,5,1,2],
    "buying_p": [0,1,1,0,1,1,0,0]
}

# Features (each row = price, rating)
x = np.column_stack((data["price"], data["rating"]))

# Labels
y = np.array(data["buying_p"])

# Split
X_train, X_test, Y_train, Y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, Y_train)

# Predict for price=900, rating=5
predict = model.predict([[900, 5]])
prob_pr = model.predict_proba([[900, 5]])

print("Predict:", predict[0])
print("Probability of buying:", prob_pr[0][1])
