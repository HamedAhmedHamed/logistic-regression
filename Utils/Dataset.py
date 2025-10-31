import h5py as hp # type: ignore
import numpy as np

class Dataset:

  @staticmethod
  def inspect_dataset(file_path: str) -> None:
    with hp.File(file_path, 'r') as hf:
      def print_tree(name: str, obj: hp.HLObject) -> None:
        depth: int = name.count('/')
        indent: str = '\t' * depth

        if isinstance(obj, hp.Group):
          print(f'{indent}📁 {name or '/'} (Group)')
        elif isinstance(obj, hp.Dataset):
          print(f'{indent}📄 {name} (Dataset) shape = {obj.shape}, dtype={obj.dtype}') # type: ignore

          if obj.dtype.kind == 'S': #type: ignore
            try:
              data = obj[:5] #type: ignore
              decoded = np.char.decode(data, 'utf-8', errors='replace') #type: ignore
              print(f"{indent}\t🔹 sample decoded: {decoded}")
            except Exception as e:
              print(f"{indent}\t⚠️ could not decode: {e}")
          
          for key, value in obj.attrs.items(): #type: ignore
            print(f'{indent}\t🔸attr: {key} = {value}')

      hf.visititems(print_tree) # type: ignore
  
  @staticmethod
  def load_datasets(file_path: str, datasets: list[str]) -> tuple[np.ndarray, ...]:
    loaded_datasets: list[np.ndarray] = []

    try:
      with hp.File(file_path, 'r') as hf:
        for name in datasets:
          if name in hf and isinstance(hf[name], hp.Dataset):
            dataset = np.array(hf[name])
            loaded_datasets.append(dataset)
          else:
            raise KeyError(f'Dataset "{name}" not found or is not a dataset in {file_path}')
    except Exception as e:
      print(f'Error loading HDF5 data from {file_path}: {e}')
      raise
    
    return tuple(loaded_datasets)