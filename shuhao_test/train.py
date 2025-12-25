
import torch, wandb, yaml
from torch.utils.data import DataLoader, random_split
from torch.nn import MSELoss
from torch_geometric.data import Batch
import numpy as np
from tqdm import tqdm
from torch_optimizer import Lamb


def train_one_epoch(model, train_loader, optimizer, loss_fn, device):
    running_loss = 0.0
    step = 0
    epoch = tqdm(train_loader)
    for batch in epoch:
        batch.to(device)  
        optimizer.zero_grad() 
        loss = loss_fn(model(batch), batch.y.float())
        running_loss += loss.item()
        step += 1
        epoch.set_postfix(loss=running_loss / step)
        loss.backward()  
        optimizer.step()  
    return running_loss/step

def evaluate_one_epoch(model, val_loader, loss_fn, device):
    running_loss = 0.0
    step = 0
    epoch = tqdm(val_loader)
    for batch in epoch:
        batch.to(device)  
        pred = model(batch) 
        loss = loss_fn(pred, batch.y.float())
        running_loss += loss.item()
        step += 1
        epoch.set_postfix(loss=running_loss / step)
    return running_loss/step

def train(model, train_loader, val_loader, optimizer, scheduler, loss_fn, max_epochs=10, early_stop_lr=1e-7, save_to='best_model.pt', run_name='run', device='cuda:0'):
    # wandb.init(project="testfield", name=run_name)
    # wandb.run.log_code(__file__)   
    best_loss = 1e10
    for epoch in range(max_epochs):
        print(f"Epoch {epoch+1} of {max_epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss = evaluate_one_epoch(model, val_loader, loss_fn, device)

        if val_loss < best_loss:
            best_loss = val_loss
            # torch.save(model.state_dict(), save_to)
            # wandb.save(save_to)

        scheduler.step(val_loss)

        print(f"Train loss: {train_loss:.4f}, Validation loss: {val_loss:.4f}, current_lr: {optimizer.param_groups[0]['lr']}")
        # wandb.log({"train_loss": train_loss, "val_loss": val_loss, "best_val_loss" : best_loss, "lr": optimizer.param_groups[0]['lr']})

        if optimizer.param_groups[0]['lr'] < early_stop_lr:
            print("Stopping early, learning rate below threshold.")
            break


if __name__ == "__main__":
    from model import MolEncoder
    from QM9Dataset import QM9Dataset
    import argparse, yaml
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", type=str, default=Path('qm9_data/'))
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--max_epochs", type=int, default=1000)
    parser.add_argument("--early_stop_lr", type=float, default=1e-6)
    parser.add_argument("--save_to", type=str, default="debugging_run.pt")
    parser.add_argument("--run_name", type=str, default="debugging_run")

    #parser.add_argument("--training_config", type=str, default='training_config.yml')
    args = parser.parse_args()

    dataset = QM9Dataset(args.data_folder)

    #np.random.seed(42)
    #np.random.shuffle(dataset)


    #separate 5% for validation
    train_dataset, val_dataset = random_split(dataset, [0.95, 0.05])
    train_loader = DataLoader(train_dataset, 
                              batch_size=args.batch_size, 
                              shuffle=True, 
                              collate_fn=Batch.from_data_list, 
                              num_workers=1, 
                              pin_memory=True
                              )
    val_loader = DataLoader(val_dataset, 
                            batch_size=args.batch_size, 
                            shuffle=True, 
                            collate_fn=Batch.from_data_list, 
                            num_workers=1, 
                            pin_memory=True
                            )
    
    model = MolEncoder()
    optimizer = Lamb(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    loss_fn = MSELoss()
    model.to(args.device)
    train(model, train_loader, val_loader, optimizer, scheduler, loss_fn, args.max_epochs, args.early_stop_lr, args.save_to, args.run_name, args.device)







