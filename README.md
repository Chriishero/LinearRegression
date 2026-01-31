# Linear Regression (from scratch)
Simple implementation of a linear regression in python, without any external library (excluding NumPy).

## Description
This project implements a basic linear regression model using either gradient descent or the normal equation. The only hyperparameters included are :
- n_iteration (>0)
- learning_rate (>0)
- method (gradient_descent or normal_equation)
- verbosity (0, 1 or 2)

## Usage
```bash
from LinearRegression.linear_regression import LinearRegression

model = LinearRegression.create_model()
```