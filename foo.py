from dataset import *
from torch.utils.data import DataLoader
import timer

# L = [f"processed_small/train/{i:03}.pt" for i in range(2, 77)]
# dataset = AIMNet2Dataset(L)
# dataloader = DataLoader(dataset, batch_size=64, collate_fn = collate_fn, shuffle=True)
# print(len(dataloader))
# with timer.time('time'):
#     for i, data in enumerate(dataloader):
#         if i % 1000 == 0: print(i)

# print(f"time to process all data: {timer.get_time('time')}")



# from torch_geometric.data import Data, Batch
# import torch
# import torch.distributed as dist
# import torch.multiprocessing as mp
# from torch.nn.parallel import DistributedDataParallel as DDP
# import os

# def ddp_setup(rank: int, world_size: int):
#    """
#    Args:
#        rank: Unique identifier of each process
#       world_size: Total number of processes
#    """
#    os.environ["MASTER_ADDR"] = "localhost"
#    os.environ["MASTER_PORT"] = "12355"
#    torch.cuda.set_device(rank)
#    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)


# def demo(rank, world_size):
#     ddp_setup(rank, world_size)
#     torch.cuda.set_device(rank)

#     model = torch.nn.Linear(10, 10).to(rank)
#     model = DDP(model, device_ids=[rank])

#     x = torch.randn(20, 10).to(rank)
#     y = model(x)

#     dist.destroy_process_group()

# # def main():
# #     world_size = torch.cuda.device_count()
# #     mp.spawn(demo, args=(world_size,), nprocs=world_size, join=True)

# # if __name__ == "__main__":
# #     main()

from torch_geometric.data import Data, Batch
import torch
from os import path
from torch import jit
from torch_geometric import utils

device = 'cpu'
max_dist = 6.0
max_edges = 6
model = jit.load('initializers/aimnet_model.jpt')
model.to(device)


def initialize(batch):
    pad_coord, pad_mask = utils.to_dense_batch(batch.x, batch.batch)
    pad_numbers, _ = utils.to_dense_batch(batch.numbers, batch.batch)
    batch_size, max_atoms = pad_mask.shape

    # Run AIMNet encoder for atom embeddings
    out = model({'coord': pad_coord, 'numbers': pad_numbers, 'charge': batch.charge})
    AIMs = out['aim'] # [batch_size, n_atoms, aim_embedding=256]
    dist_matrices = out['d_ij'] # [batch_size, n_atoms, n_atoms]
    print(AIMs[:,:,:5])
    batch.x = AIMs[pad_mask] # [batch_size, aim_embedding=256]

    # Mask to keep only non-pad distances
    mask = pad_mask.unsqueeze(1) & pad_mask.unsqueeze(2) # [batch_size, max_atoms, max_atoms]
    # Mask to remove self-edges
    mask &= ~torch.eye(max_atoms, dtype=bool, device=device).unsqueeze(0) # [1, max_atoms, max_atoms]
    # Mask to remove edges with distance > `max_dist`
    if max_dist is not None: mask &= (dist_matrices <= max_dist) # [batch_size, max_atoms, max_atoms]
    # Mask to keep the smallest `max_edges` edges
    if max_edges is not None and max_edges < max_atoms * max_atoms:
        mask_flat = torch.full((batch_size, max_atoms * max_atoms), False, dtype=bool, device=device)
        dist_flat = dist_matrices.view(batch_size, -1) # [batch_size, max_atoms * max_atoms]
        _, top_indices = torch.topk(dist_flat, dim=1, k=max_edges, largest=False)
        mask_flat.scatter_(1, top_indices, True)
        mask &= mask_flat.view((batch_size, max_atoms, max_atoms))

    # Edges indices from `src` to `dst`
    batch_idx, src, dst = mask.nonzero(as_tuple=True)
    # `Batch` edge indices start from cumulative sum of # atoms in batch
    offset = batch.ptr[batch_idx]
    weights = dist_matrices[batch_idx, src, dst]

    # Set edge embeddings
    batch.edge_index = torch.stack([src + offset, dst + offset])
    batch.edge_attr = weights.unsqueeze(1)
        
w = torch.randn((1, 3)) # 1 atom molecule
x = torch.randn((4, 3)) # 4 atom molecule
y = torch.randn((5, 3)) # 5 atom molecule
z = torch.randn((9, 3)) # 9 atom molecule

w_far = w * 100
x_far = x * 100
y_far = y * 100
z_far = z * 100

data_w =     Data(x=w,     numbers=torch.full((1,), 8), charge=torch.zeros(1), y=torch.full((1, 4), 15120))
data_w_far = Data(x=w_far, numbers=torch.full((1,), 8), charge=torch.zeros(1), y=torch.full((1, 4), 15121))
data_x =     Data(x=x,     numbers=torch.full((4,), 8), charge=torch.zeros(1), y=torch.full((1, 4), 15122))
data_x_far = Data(x=x_far, numbers=torch.full((4,), 8), charge=torch.zeros(1), y=torch.full((1, 4), 15123))
data_y =     Data(x=y,     numbers=torch.full((5,), 8), charge=torch.zeros(1), y=torch.full((1, 4), 15124))
data_y_far = Data(x=y_far, numbers=torch.full((5,), 8), charge=torch.zeros(1), y=torch.full((1, 4), 15125))
data_z =     Data(x=z,     numbers=torch.full((9,), 8), charge=torch.zeros(1), y=torch.full((1, 4), 15126))
data_z_far = Data(x=z_far, numbers=torch.full((9,), 8), charge=torch.zeros(1), y=torch.full((1, 4), 15127))

batch1 = Batch.from_data_list([data_w, data_w_far, data_x])
batch2 = Batch.from_data_list([data_w, data_x, data_x_far])
batch3 = Batch.from_data_list([data_w, data_y, data_z])
batch4 = Batch.from_data_list([data_w, data_w_far])
batch5 = Batch.from_data_list([data_w, data_z_far])
batch6 = Batch.from_data_list([data_x])
batch7 = Batch.from_data_list([data_w_far, data_x_far, data_y_far, data_z_far])
batch8 = Batch.from_data_list([data_w, data_w_far, data_x, data_x_far, data_y, data_y_far, data_z, data_z_far])

initialize(batch1)
print(batch1.x[:,:5])