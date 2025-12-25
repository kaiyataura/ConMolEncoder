import torch, numpy as np, bisect
from torch.utils.data import Dataset
from torch_geometric.data import Data

class QM9Dataset(Dataset):
    def __init__(self, root):
        super().__init__()

        self.data = []
        self.aggregate_lengths = [0]

        for path in root.glob('*.pt'):
            self.data.append(torch.load(path, mmap=True))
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
        
        data= Data(
                x=self.data[file_idx]["x"][elem_idx],
                edge_index=self.data[file_idx]["edge_index"],
                edge_attr=self.data[file_idx]["edge_attr"][elem_idx].unsqueeze(1),
                y=self.data[file_idx]["y"][elem_idx].unsqueeze(1))
        # print(data)
        return data