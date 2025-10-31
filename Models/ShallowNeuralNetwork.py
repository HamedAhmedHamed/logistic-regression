from typing import Protocol
import numpy as np
import numpy.typing as npt
from .DLTypes import *

# usage of Protocol instead of ABC is because ShallowNN acts as an interface more than an ABC

class ShallowNeuralNetwork(Protocol):

  def _init_parameters(self, dim: int) -> Params:
    """
    Creates a column vector of shape (dim, 1) for w (e.g., weights), and initializes b (e.g., bias) to 0.0

    Arguments:
      dim (int): Size of column vector w
    
    Returns:
      parmas (tuple[npt.NDArray[np.float64], f64]):
        - w (npt.NDArray[np.float64]): initialized column vector weights of shape (dim, 1)
        - b (f64): initialized scalar bias
    """
    ...

  def _propagate(
    self,
    p: Params,
    X: npt.NDArray[np.float64],
    Y: npt.NDArray[np.float64]
  ) -> tuple[Grads, np.float64]:
    """
    Forward and backward propagation that computes the cost function and it's gradients

    Arguments:
      w (npt.NDArray[np.float64]): weights, a column vector of shape (num_px * num_px * 3, 1)
      b (f64): bias
      X (npt.NDArray[np.float64]): data matrix of shape (num_px * num_px * 3, m). (e.g., m: # of examples)
      Y (npt.NDArray[np.float64]): truth label row vector of shape (1, m). (e.g. if right_prediction then 1, else 0)
    
    Returns:
      A tuple containing:
        grads (dict[str, npt.NDArray[np.float64] | f64]):
          - dw (npt.NDArray[np.float64]): gradients of weights 
          - db (f64): gradient of bias
        cost (list[f64]): cost
    """
    ...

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
    """
    Gradient descent algorithm

    Arguments:
      w (npt.NDArray[np.float64]): weights, a column vector of shape (num_px * num_px * 3, 1)
      b (f64): bias
      X (npt.NDArray[np.float64]): data matrix of shape (num_px * num_px * 3, m). (e.g., m: # of examples)
      Y (npt.NDArray[np.float64]): truth label row vector of shape (1, m). (e.g. if right_prediction then 1, else 0)
      num_iterations (int): number of iterations of the optimization loop
      learning_rate (float | f64): learning rate of the gradient descent update rule
      print_cost (bool): if True, print the loss every 100 steps
    
    Returns:
      A tuple containing:
        params (dict[npt.NDArray[np.float64] | f64]):
          - w (npt.NDArray[np.float64]): initialized column vector weights of shape (dim, 1)
          - b (f64): initialized scalar bias
        
        grads (dict[str, npt.NDArray[np.float64] | f64]):
          - dw (npt.NDArray[np.float64]): gradients of weights 
          - db (f64): gradient of bias
        
        costs (list[f64]): list of all the costs computed during the optimization, this will be used to plot the learning curve.
    """
    ...
  
  def predict(
    self,
    p: Params,
    X: npt.NDArray[np.float64]
  ) -> npt.NDArray[np.float64]:
    """
    Predict whether label is 0 or 1 using params (w, x)

    Arguments:
      w (npt.NDArray[np.float64]): weights, a column vector of shape (num_px * num_px * 3, 1)
      b (f64): bias
      X (npt.NDArray[np.float64]): data matrix of shape (num_px * num_px * 3, m). (e.g., m: # of examples)
    
    Returns:
      Y_prediction (npt.NDArray[np.float64]): a vector containing all predictions (0/1) for the examples in X
    """
    ...
  
  def fit(
    self,
    X_train: npt.NDArray[np.float64],
    Y_train: npt.NDArray[np.float64],
    X_test: npt.NDArray[np.float64],
    Y_test: npt.NDArray[np.float64],
  ) -> ModelDict:
    """
    Model

    Arguments:
      X_train (npt.NDArray[np.float64]): training set represented by a numpy array of shape (num_px * num_px * 3, m_train)
      Y_train (npt.NDArray[np.float64]): training labels represented by a numpy array (vector) of shape (1, m_train)
      X_test (npt.NDArray[np.float64]): test set represented by a numpy array of shape (num_px * num_px * 3, m_test)
      Y_test (npt.NDArray[np.float64]): test labels represented by a numpy array (vector) of shape (1, m_test)
      num_iterations (int): hyperparameter representing the number of iterations to optimize the parameters
      learning_rate (float | f64): hyperparameter representing the learning rate used in the update rule of optimize()
      print_cost (bool): Set to True to print the cost every 100 iterations
    
    Returns:
      A dictionary containing:
      - costs (list[f64])
      - Y_prediction_test (npt.NDArray[np.float64])
      - Y_prediction_train (npt.NDArray[np.float64])
      - w (npt.NDArray[np.float64])
      - b (f64)
      - learning_rate (f64)
      - num_iterations (int)
    """
    ...