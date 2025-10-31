from .DLTypes import *
from .Activation import Activation
import numpy as np
import numpy.typing as npt

class LogisticRegressionModel:
  def __init__(
    self,
    num_iterations: int = 2000,
    learning_rate: float = 0.5,
    print_cost: bool = False
  ) -> None:
    # constructor should only initialize state, not train the model (not do side-effects)
    self.__num_iterations = num_iterations
    self.__learning_rate = learning_rate
    self.__print_cost = print_cost
    self.__params: Params
    self.__costs: list[np.float64] = []

  def _init_parameters(self, dim: int) -> Params:
    params: Params = {
      'w': np.zeros((dim, 1), dtype=np.float64),
      'b': np.float64(0)
    }
    return params

  def _propagate(
    self,
    p: Params,
    X: npt.NDArray[np.float64],
    Y: npt.NDArray[np.float64]
  ) -> tuple[Grads, np.float64]:

    m = X.shape[1]

    # forward propagation
    Z = np.dot(p['w'].T, X) + p['b']
    A = Activation.sigmoid(Z)

    cost: np.float64 = np.squeeze(
      - (1 / m) * np.sum(np.multiply(Y, np.log(A)) + np.multiply((1 - Y), np.log(1 - A)))
    )

    # backward propagation
    dw: npt.NDArray[np.float64] = np.dot(X, (A - Y).T) / m
    db: np.float64 = np.sum(A - Y) / m

    grads: Grads = {
      'dw': dw,
      'db': db
    }

    return (grads, cost)

  # gradient descent
  def _optimize(
    self,
    p: Params,
    X: npt.NDArray[np.float64],
    Y: npt.NDArray[np.float64],
    num_iterations: int = 100,
    learning_rate: float = 0.009,
    print_cost: bool = False
  ) -> tuple[
    Params,
    Grads,
    list[np.float64]
  ]:

    costs: list[np.float64] = []

    # grands is possibly unbound problem
    grads: Grads = {
      'dw': np.zeros_like(p['w']),
      'db': np.float64(0)
    }

    for i in range(num_iterations):

      grads, cost = self._propagate(p, X, Y)

      p['w'] -= np.multiply(learning_rate, grads['dw'], dtype=np.float64)
      p['b'] -= np.multiply(learning_rate, grads['db'], dtype=np.float64)

      if i % 100 == 0:
        costs.append(cost)
        if print_cost:
          print(f"Cost after iterations {i}: {cost}")

    return (p, grads, costs)

  def predict(
    self,
    p: Params,
    X: npt.NDArray[np.float64]
  ) -> npt.NDArray[np.float64]:

    m = X.shape[1] 
    Y_prediction = np.zeros((1, m), dtype=np.float64)
    p['w'] = p['w'].reshape(X.shape[0], 1)

    Z: npt.NDArray[np.float64] = np.dot(p['w'].T, X) + p['b']

    A = Activation.sigmoid(Z)

    # for i in range(A.shape[1]):
    #   if A[0, i] > 0.5:
    #     Y_prediction[0, i] = 1
    #   else:
    #     Y_prediction[0, i] = 0
    Y_prediction = A > 0.5
    
    return Y_prediction.astype(np.float64)

  def fit(
    self,
    X_train: npt.NDArray[np.float64],
    Y_train: npt.NDArray[np.float64],
    X_test: npt.NDArray[np.float64],
    Y_test: npt.NDArray[np.float64],
  ) -> ModelDict:

    self.__params = self._init_parameters(X_train.shape[0])
    params, _grads, costs = self._optimize(
      self.__params, X_train, Y_train, self.__num_iterations,
      self.__learning_rate, self.__print_cost
    )

    Y_prediction_test = self.predict(params, X_test)
    Y_prediction_train = self.predict(params, X_train)

    if self.__print_cost:
      train_acc = 100 - np.mean(np.abs(Y_prediction_train - Y_train)) * 100
      test_acc = 100 - np.mean(np.abs(Y_prediction_test - Y_test)) * 100
      print(f'train accuracy: {train_acc}%')
      print(f'test accuracy: {test_acc}%')

    d: ModelDict = {
      'costs': costs,
      'Y_prediction_test': Y_prediction_test,
      'Y_prediction_train': Y_prediction_train,
      'params': params,
      'num_iterations': self.__num_iterations,
      'learning_rate': np.float64(self.__learning_rate)
    }

    return d