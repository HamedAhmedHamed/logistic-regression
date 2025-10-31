import numpy.typing as npt
import numpy as np

class Activation:
  @staticmethod
  def sigmoid(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return (1 / (1 + np.exp(-z))).astype(z.dtype)

  @staticmethod
  def tanh(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    ...

  @staticmethod
  def relu(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    ...

  @staticmethod
  def leaky_relu(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    ...