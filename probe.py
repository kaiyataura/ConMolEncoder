from encoder_model import EncoderModel
from dataset import *
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from torch.nn import Linear
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_optimizer import Lamb
import wandb
import torch.nn as nn
from sklearn.metrics import roc_auc_score

class EmbeddingDataset(Dataset):
    def __init__(self, data_dir, encoder_path, device='cuda:0'):
        model = EncoderModel.load_model(encoder_path, device=device).eval()
        dataset = MoleculeDataset(data_dir, True)
        loader = DataLoader(dataset, 128, False, num_workers=4, collate_fn=collate_fn, pin_memory=True)
        embeds = []
        self.target = []
        for batch in tqdm(loader, desc='Generating Embeddings'):
            batch.numbers[batch.numbers > 63]  = 1 # temporary fix (current models dont support > 64)
            embeds.append(model.encode(batch.to(device)).to('cpu'))
            self.target.append(batch.target)
        self.embeddings = torch.concat(embeds).detach()
        if torch.isnan(self.embeddings).any().item():
            print("WARNING: REPLACING NAN WITH 0, MAY CAUSE SERIOUS ISSUES")
            print(f"number of nans: {torch.isnan(self.embeddings).sum()}")
            self.embeddings[torch.isnan(self.embeddings)] = 0.0
        if (self.embeddings > 50.0).any().item():
            print("WARNING: REPLACING LARGEs WITH 50.0, MAY CAUSE SERIOUS ISSUES")
            print(f"number of nans: {(self.embeddings > 50.0).sum()}")
            self.embeddings[self.embeddings > 50.0] = 50.0
        self.target = torch.concat(self.target, dim=0).to("cpu")
        self.target_size = 1 if len(self.target.shape) == 1 else self.target.shape[1]

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, index):
        return Data(x=self.embeddings[index].unsqueeze(0), target=self.target[index].unsqueeze(0))

def train_one_epoch(model, train_loader, optimizer, loss_function, device):
    running_loss = 0.0
    epoch = tqdm(train_loader)
    for i, batch in enumerate(epoch):
        batch.to(device)
        # if torch.isnan(batch.target).any().item(): continue
        optimizer.zero_grad()
        res = model(batch.x)
        if res.shape[1] == 1:
            # predicting a single point, then in that case, the above code does not
            # generate a [batch, 1] shape, but instead just a [batch]
            res = res.squeeze()
        assert res.shape == batch.target.shape
        indices = torch.isnan(batch.target)
        res[indices] = 0.0
        batch.target[indices] = 0.0
        loss = loss_function(res, batch.target)

        # loss = torch.nan_to_num(mask, nan=torch.tensor(0.0, requires_grad=True))
        # if loss.numel() != 0:
        #     loss = torch.mean(loss)
        # else:
        #     loss = torch.tensor(0.0, requires_grad=True)
        running_loss += loss.item()
        epoch.set_postfix(dict(avg_loss=running_loss / (i + 1), loss=loss.item()))
        loss.backward()
        optimizer.step()
    return running_loss / len(train_loader)

@torch.inference_mode()
def evaluate_one_epoch(model, val_loader, loss_function, device):
    model.eval()
    running_loss = 0.0
    epoch = tqdm(val_loader)
    for i, batch in enumerate(epoch):
        batch.to(device)
        res = model(batch.x)
        if res.shape[1] == 1:
            # predicting a single point, then in that case, the above code does not
            # generate a [batch, 1] shape, but instead just a [batch]
            res = res.squeeze()
        assert res.shape == batch.target.shape
        indices = torch.isnan(batch.target)
        res[indices] = 0.0
        batch.target[indices] = 0.0
        loss = loss_function(res, batch.target)

        running_loss += loss.item()
        epoch.set_postfix(dict(avg_loss=running_loss / (i + 1), loss=loss.item()))
    model.train()
    return running_loss / len(val_loader)

@torch.inference_mode()
def test(model, test_loader, device):
    model.eval()
    epoch = tqdm(test_loader)
    running_loss = 0.0
    x = []
    y = []
    for i, batch in enumerate(epoch):
        batch.to(device)
        res = model(batch.x)
        if res.shape[1] == 1:
            res = res.squeeze()
        assert res.shape == batch.target.shape
        indices = ~torch.isnan(batch.target)
        res = res[indices]
        batch.target = batch.target[indices]
        x.append(res.flatten().detach().to("cpu"))
        y.append(batch.target.flatten().detach().to("cpu"))
    x = torch.concat(x).to(torch.float64)
    y = torch.concat(y).to(torch.float64)
    return roc_auc_score(y, x)


def train(run_name, data_path, encoder_path, save_path, loss_function):
    num_epochs = 1000
    batch_size = 1024
    lr = 0.001
    device = 'cuda:1'

    molecular_embedding_size = torch.load(encoder_path, map_location='cpu', weights_only=False, mmap=True)['args']['molecular_embedding_size']
    dataset = EmbeddingDataset(data_path, encoder_path, device)
    target_size = dataset.target_size
    model = Linear(molecular_embedding_size, target_size, device=device)

    train_dataset, val_dataset, test_dataset = random_split(dataset, [0.8, 0.1, 0.1])
    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              collate_fn=Batch.from_data_list,
                              shuffle=True,
                              num_workers=4,
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, 
                            batch_size=batch_size,
                            collate_fn=Batch.from_data_list,
                            shuffle=True,
                            num_workers=4,
                            pin_memory=True)
    test_loader = DataLoader(test_dataset,
                             batch_size=batch_size,
                             collate_fn=Batch.from_data_list,
                             shuffle=True,
                             num_workers=4,
                             pin_memory=True)

    optimizer = Lamb(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, patience=10, factor=0.5) # changed to 10

    wandb.init(project='Contrastive-Encoder-Fullsize', name=run_name)

    best_loss = 1e10
    for epoch in range(num_epochs):
        print(f"Epoch {epoch + 1} of {num_epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_function, device)
        val_loss = evaluate_one_epoch(model, val_loader, loss_function, device)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), save_path)
            wandb.save(save_path)

        # scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}, "
            f"Validation Loss: {val_loss:.4f}, "
            f"Current LR: {optimizer.param_groups[0]['lr']}")

        test_results = dict()
        if (epoch + 1) % 100 == 0: 
            auroc_score = test(model, test_loader, device)
            print(f"test score after {epoch + 1} epochs: {auroc_score}")
            test_results["test_auroc"] = auroc_score
            # wandb.log({"test_auroc":auroc_score * 100})
        
        wandb.log(dict(
            train_loss=train_loss, 
            val_loss=val_loss,
            best_val_loss=best_loss,
            lr=optimizer.param_groups[0]['lr']
        ) | test_results)

    wandb.finish()
        
    
if __name__ == '__main__':
    # train('AimnetAttnPool1024Probe', 'data/aimnet/energy_medium', 'saves/contrastive_model3_newaim.pt',    'aimnet_attnpool_1024_probe.pt')
    # train('AimnetAttnPool64Probe',   'data/aimnet/energy_medium', 'saves/contrastive_model3_newaim_64.pt', 'aimnet_attnpool_64_probe.pt')
    # train('AimnetMultiPool64Probe',  'data/aimnet/energy_medium', 'saves/contrastive_multipool_64.pt',     'aimnet_multipool_64_probe.pt')
    # train('QM9AttnPool1024Probe',    'data/qm9/energy',           'saves/contrastive_model3_newaim.pt',    'qm9_attnpool_1024_probe.pt')
    # train('QM9AttnPool64Probe',      'data/qm9/energy',           'saves/contrastive_model3_newaim_64.pt', 'qm9_attnpool_64_probe.pt')
    # train('QM9MultiPool64Probe',     'data/qm9/energy',           'saves/contrastive_multipool_64.pt',     'qm9_multipool_64_probe.pt')

    loss_function = nn.BCEWithLogitsLoss() # reduction to deal with NaNs

    # moleval benchmarks:
    encoder_dir = "/home/sheng_shu/ConMolEncoder2-main/saves/contrastive_multipool_64.pt"
    train("AimnetMultiPool64Probe_bace", 
          "/storage/users/sheng_shu/grapheval_data/probe_datasets/bace",
          encoder_dir,
          "/storage/users/sheng_shu/misc/sheng_saves/AimnetMP64_bace.pt",
          loss_function)
    train("AimnetMultiPool64Probe_BBBP", 
          "/storage/users/sheng_shu/grapheval_data/probe_datasets/BBBP",
          encoder_dir,
          "/storage/users/sheng_shu/misc/sheng_saves/AimnetMP64_BBBP.pt",
          loss_function)
    train("AimnetMultiPool64Probe_clintox", 
          "/storage/users/sheng_shu/grapheval_data/probe_datasets/clintox",
          encoder_dir,
          "/storage/users/sheng_shu/misc/sheng_saves/AimnetMP64_clintox.pt",
          loss_function)
    train("AimnetMultiPool64Probe_HIV", 
          "/storage/users/sheng_shu/grapheval_data/probe_datasets/HIV",
          encoder_dir,
          "/storage/users/sheng_shu/misc/sheng_saves/AimnetMP64_HIV.pt",
          loss_function)
    train("AimnetMultiPool64Probe_muv", 
          "/storage/users/sheng_shu/grapheval_data/probe_datasets/muv",
          encoder_dir,
          "/storage/users/sheng_shu/misc/sheng_saves/AimnetMP64_muv.pt",
          loss_function)
    train("AimnetMultiPool64Probe_sider",  # data not ready yet
          "/storage/users/sheng_shu/grapheval_data/probe_datasets/sider",
          encoder_dir,
          "/storage/users/sheng_shu/misc/sheng_saves/AimnetMP64_sider.pt",
          loss_function)
    train("AimnetMultiPool64Probe_tox21", 
          "/storage/users/sheng_shu/grapheval_data/probe_datasets/tox21",
          encoder_dir,
          "/storage/users/sheng_shu/misc/sheng_saves/AimnetMP64_tox21.pt",
          loss_function)
    train("AimnetMultiPool64Probe_toxcast", 
          "/storage/users/sheng_shu/grapheval_data/probe_datasets/toxcast",
          encoder_dir,
          "/storage/users/sheng_shu/misc/sheng_saves/AimnetMP64_toxcast.pt",
          loss_function)



    # fix for dimensions below uncomment for a BAD TIME
    # for directory in os.listdir("/storage/users/sheng_shu/grapheval_data/probe_datasets"):
    #     for file in os.listdir(f"/storage/users/sheng_shu/grapheval_data/probe_datasets/{directory}"):
    #         data = torch.load(f"/storage/users/sheng_shu/grapheval_data/probe_datasets/{directory}/{file}")
    #         data["target"] = data["target"].unsqueeze(1)
    #         torch.save(data, f"/storage/users/sheng_shu/grapheval_data/probe_datasets/{directory}/{file}")

