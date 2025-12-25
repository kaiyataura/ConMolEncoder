from torch.utils.data import DataLoader
from dataset import MoleculeDataset, collate_fn
import torch, numpy as np
from encoder_model import EncoderModel
from tqdm import tqdm

@torch.inference_mode()
def find_closest_match(
        encode_fn, 
        k: int, 
        embedding: torch.Tensor,
        data_directory: str, 
        batch_size: int,
        device="cpu"
        ):
    dataset = MoleculeDataset(data_directory, preload=True, include_idx=True)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn, shuffle=False)

    top_dists = torch.full((k,), torch.nan, dtype=torch.float32, device=device)
    top_idx = torch.full((k,), -1, dtype=int, device=device)
    for batch in tqdm(loader):
        batch = batch.to(device)
        embeddings = encode_fn(batch) # [batch_size, embedding_size]
        dists = torch.concat([top_dists, ((embeddings - embedding) ** 2).sum(1)])
        top_dists, indices = torch.topk(dists, min(k, len(dists)), largest=False)
        mask = indices < k
        top_idx[mask] = top_idx[indices[mask]].ravel()
        top_idx[~mask] = batch.idx[indices[~mask] - k].ravel()
    mask = ~torch.isnan(top_dists)
    return top_dists[mask], [dataset[i] for i in top_idx[mask]]


if __name__ == '__main__':
    device = 'cuda:0'
    model = EncoderModel.load_model('saves/fingergunv2.pt', device=device)
    model.eval()

    def encode(x): 
        return model.encode(x)[1]

    conformers = MoleculeDataset("data/aimnet/conformers").sections()
    conf_embeds = {k:encode(v.to(device)) for k,v in conformers.items()}

    dists1, matches1 = find_closest_match(
        encode,
        20,
        conf_embeds['butane'][0] + conf_embeds['1-propanol'][0] - conf_embeds['propane'][0],
        'data/aimnet/large',
        512,
        device
    )
    print([m.smiles.item() for m in matches1])