import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import KeyEvent

class Window:

  @staticmethod
  def browse_dataset(dataset: np.ndarray) -> None:
    fig, ax = plt.subplots(nrows=1, ncols=1) #type: ignore
    i: int = 0

    img_display = ax.imshow(dataset[i]) #type: ignore
    ax.set_title(f'Image {i + 1}/{len(dataset)}') #type: ignore

    def on_key(e: KeyEvent) -> None:
      nonlocal i

      if e.key == 'right':
        i = (i + 1) % len(dataset)
      elif e.key == 'left':
        i = (i - 1) % len(dataset)
      else:
        return

      img_display.set_data(dataset[i])
      ax.set_title(f'Image {i + 1}/{len(dataset)}') #type: ignore
      fig.canvas.draw_idle() # type: ignore

    fig.canvas.mpl_connect('key_press_event', on_key) # type: ignore
    plt.show() # type: ignore

  @staticmethod
  def browse_prediction(dataset: np.ndarray, prediction: np.ndarray) -> None:
    fig, ax = plt.subplots() # type: ignore
    i = 0

    prediction = np.squeeze(prediction)
    labels = ['No Cat', 'Cat']

    img_display = ax.imshow(dataset[i]) # type: ignore
    ax.set_title(f'{labels[int(prediction[i])]} ({i + 1}/{len(dataset)})') # type: ignore
    ax.axis('off')

    def on_key(e: KeyEvent) -> None:
      nonlocal i
      if e.key == 'right':
        i = (i + 1) % len(dataset)
      elif e.key == 'left':
          i = (i - 1) % len(dataset)
      else:
        return

      img_display.set_data(dataset[i])
      ax.set_title(f'{labels[int(prediction[i])]} ({i + 1}/{len(dataset)})') # type: ignore
      fig.canvas.draw_idle() # type: ignore

    fig.canvas.mpl_connect('key_press_event', on_key) # type: ignore
    plt.show() # type: ignore