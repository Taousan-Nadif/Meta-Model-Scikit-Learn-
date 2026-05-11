from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV,train_test_split
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from sklearn.ensemble import StackingRegressor,RandomForestRegressor,GradientBoostingRegressor
import numpy as np


x,y = fetch_california_housing(return_X_y=True)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.3,random_state=42)

x = np.array(x)
y = np.array(y)

pipe_lr = Pipeline([
    ("poly", PolynomialFeatures(degree=2)),   
    ("scaler", StandardScaler()),               
    ("model", LinearRegression())             
])

pipe_rf = Pipeline([
    ("model",RandomForestRegressor())
])

pipe_gb = Pipeline([
    ("model",GradientBoostingRegressor())
])

stack = StackingRegressor(estimators=[("poly_ir",pipe_lr),("rf",pipe_rf),("gd",pipe_gb)],
                          final_estimator=Ridge()
)

param_grid = {
    "final_estimator__alpha" : [0.01,0.1,1,5,10,100,1000]
}

grid = GridSearchCV(
    stack,
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=1
)  
grid.fit(x_train,y_train)
y_pred = grid.predict(x_test)

print(f"r^2 score : {r2_score(y_test,y_pred)}\nMSE : {mean_squared_error(y_test,y_pred)}\nMAE : {mean_absolute_error(y_test,y_pred)}")







