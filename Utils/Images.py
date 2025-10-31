import numpy as np
import numpy.typing as npt

class Images:
  @staticmethod
  def standardize_imgs(dataset: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
    return dataset / 255.0
  
  @staticmethod
  def flatten_imgs(dataset: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    return dataset.reshape(dataset.shape[0], -1).T
  
  @staticmethod
  def reshape_imgs(dataset: npt.NDArray[np.float64], num_px: int) -> npt.NDArray[np.uint8]:
    return dataset.T.reshape((-1, num_px, num_px, 3)).astype(np.uint8)