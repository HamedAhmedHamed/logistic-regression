import numpy as np
import numpy.typing as npt
from typing import TypedDict

# f32: TypeAlias = np.float32
# f64: TypeAlias = np.float64

# T = TypeVar('T', f32, f64)
# NpArr: TypeAlias = npt.NDArray[T]

class Params(TypedDict):
  w: npt.NDArray[np.float64]
  b: np.float64

class Grads(TypedDict):
  dw: npt.NDArray[np.float64]
  db: np.float64

class ModelDict(TypedDict):
  costs: list[np.float64]
  Y_prediction_test: npt.NDArray[np.float64]
  Y_prediction_train: npt.NDArray[np.float64]
  params: Params 
  learning_rate: np.float64
  num_iterations: int