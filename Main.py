from Models import LogisticRegressionModel as LGModel, ShallowNeuralNetwork as ShallowNN
from Utils import Dataset, Images, Window

TRAINING_PATH: str = 'Datasets/cats/train_catvnoncat.h5'
TESTING_PATH: str = 'Datasets/cats/test_catvnoncat.h5'

def main() -> None:
  train_set_x, train_set_y = Dataset.load_datasets(TRAINING_PATH, ['train_set_x', 'train_set_y'])
  test_set_x, test_set_y = Dataset.load_datasets(TESTING_PATH, ['test_set_x', 'test_set_y'])

  train_set_x = Images.standardize_imgs(
    Images.flatten_imgs(train_set_x)
  )
  test_set_x = Images.standardize_imgs(
    Images.flatten_imgs(test_set_x)
  )

  model: ShallowNN = LGModel(num_iterations=5000, learning_rate=0.005, print_cost=True)
  d = model.fit(train_set_x, train_set_y, test_set_x, test_set_y)

  Window.browse_prediction(
    Images.reshape_imgs(test_set_x, 64),
    d['Y_prediction_test']
  )

if __name__ == '__main__':
  main()