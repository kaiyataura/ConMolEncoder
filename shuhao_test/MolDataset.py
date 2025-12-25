import torch, numpy as np, bisect
from torch.utils.data import Dataset
from torch_geometric.data import Data

'''
By defalut, torch_geometric.data.Dataset assume you have a folder with two subfolders, "raw" and "processed"
Your "raw_data" files are stored in the raw folder, and you have a process method to process them into torch_geometric.data.Data objects
When processing "raw_data" files, you read graph and properties from them, process each graph into a torch_geometric.data.Data object
then you save torch_geometric.data.Data objects as .pt files into the "processed" folder. 

This design is not suitable for our use case, because 
1. the method we process each graph is slow and may need to be run in parallel
2. we want to use other trained models to generate labels for each graph, which requires batching and running on GPU
3. we are exploring different models and labels and we need to frequently change the processing method
Therefore, I would rather have .pt files ready first and then simply use torch_geometric.data.Dataset to load preprocessed .pt files

Below is a simplified version of torch_geometric.data.Dataset, it simply scan the root folder for .pt files and load them
This seems has no difference compares to torch.data.Dataset, but just to avoid potential issues I modify torch_geometric.data.Dataset instead
'''

class MolDataset(Dataset):
    def __init__(self, root):
        super().__init__()

        self.data = []
        self.aggregate_lengths = [0]
        for path in [root / f'{i:03}.npz' for i in range(3, 28)]:
            self.data.append(np.load(path))
            num_structures = self.data[-1]["y"].shape[0]
            self.aggregate_lengths.append(self.aggregate_lengths[-1] + num_structures)
        self.aggregate_lengths.pop(0)

    def __len__(self):
        return self.aggregate_lengths[-1]

    def __getitem__(self, idx):
        """ - Equivalent to __getitem__ in pytorch
            - Is not needed for PyG's InMemoryDataset
        """

        file_idx = bisect.bisect_right(self.aggregate_lengths, idx)
        offset = 0 if file_idx == 0 else self.aggregate_lengths[file_idx - 1]
        elem_idx = idx - offset
        
        return Data(
                x=self.data[file_idx]["x"][elem_idx],
                edge_index=self.data[file_idx]["edge_index"],
                edge_attr=self.data[file_idx]["edge_attr"][elem_idx],
                y=self.data[file_idx]["y"][elem_idx])