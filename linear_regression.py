import numpy as np
from numpy.typing import ArrayLike
from typing import Dict, Self


class LinearRegression:
	def __init__(self, n_iteration: int = 100, learning_rate: float = 0.1,
			  method: str = "gradient_descent", verbosity: int = 1) -> None:
		self.__n_iteration = n_iteration
		self.__learning_rate = learning_rate
		self.__method = method
		self.__verbosity = verbosity

		self.__theta: ArrayLike = None
		self.__m: float = 0
		self.__n: float = 0
		self.__cost_history: list[float] = []

	theta = property(lambda self: self.__theta)
	m = property(lambda self: self.__m)
	n = property(lambda self: self.__n)
	cost_history = property(lambda self: self.__cost_history)
	
	def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
		X = np.array(X)
		y = np.array(y).reshape(-1, 1)

		if not self._has_intercept(X):
			X = np.hstack([np.ones((X.shape[0], 1)), X])

		self._optimisation(X, y)

		return self
	
	def predict(self, X: ArrayLike) -> ArrayLike:
		X = np.array(X)

		if not self._has_intercept(X):
			X = np.hstack([np.ones((X.shape[0], 1)), X])

		return self._hypothesis(X)
	
	def get_params(self) -> Dict:
		return {
			"n_iteration": self.__n_iteration,
			"learning_rate": self.__learning_rate,
			"learning_method": self.__method,
			"verbosity": self.__verbosity
		}
	
	def _has_intercept(self, X: ArrayLike) -> bool:
		return np.allclose(X[:, 0], 1)
	
	def _hypothesis(self, X: ArrayLike) -> ArrayLike:
		return X @ self.theta
	
	def _loss_function(self, hypothesis: ArrayLike, y: ArrayLike) -> float:
		return 1/(2 * self.m) * np.sum((hypothesis - y) ** 2)
	
	def _compute_gradient(self, X: ArrayLike, y: ArrayLike, hypothesis: ArrayLike) -> ArrayLike:
		return 1/self.m * (X.T @ (hypothesis - y))
	
	def _normal_equation(self, X: ArrayLike, y: ArrayLike) -> ArrayLike:
		return np.linalg.pinv(X.T @ X) @ X.T @ y

	def _optimisation(self, X: ArrayLike, y: ArrayLike) -> None:
		self.__m = X.shape[0]
		self.__n = X.shape[1]
		self.__theta = np.zeros((self.n, 1))

		if self.__method == "gradient_descent":
			if self.__verbosity > 0:
				print("LinearRegression: Gradient Descent")

			try:
				for i in range(0, self.__n_iteration):
					hypothesis = self._hypothesis(X)
					gradient = self._compute_gradient(X, y, hypothesis)
					self.__theta -= self.__learning_rate * gradient
					hypothesis = self._hypothesis(X)
					self.__cost_history.append(self._loss_function(hypothesis, y))

					if self.__verbosity == 2:
						print(f"Gradient Descent, iter {i} - Loss : {self.cost_history[i]}")
			except Exception as e:
				print(f"An error occured: {e}")

		elif self.__method == "normal_equation":
			if self.__verbosity > 0:
				print("LinearRegression: Normal Equation")

			try:
				self.__theta = self._normal_equation(X, y)
				self.__cost_history.append(self._loss_function(self._hypothesis(X), y))

				if self.__verbosity == 2:
						print(f"Normal Equation, Loss : {self.cost_history[0]}")
			except Exception as e:
				print(f"An error occured: {e}")

		else:
			raise ValueError(f"Unexpected 'self.__method' value: {self.__method}")

	@classmethod
	def create_model(cls, n_iteration: int = 100, learning_rate: float = 0.1,
			  method: str = "gradient_descent", verbosity: int = 1) -> Self:
		if n_iteration < 0:
			raise ValueError("Hyperparameter 'n_iteration' cannot be inferior to 0")

		if learning_rate < 0:
			raise ValueError("Hyperparameter 'learning_rate' cannot be inferior to 0")

		if method not in ["gradient_descent", "normal_equation"]:
			if not isinstance(method, str):
				raise TypeError("Hyperparameter 'method' must be a string")
			raise ValueError("Hyperparameter 'method' cannot be different of 'gradient_descent' or 'normal_equation'")

		if verbosity < 0 or verbosity > 2:
			raise ValueError("Hyperparameter 'verbosity' must be between 0 and 2")
		
		return cls(n_iteration, learning_rate, method, verbosity)
		