import torch, wandb, random, argparse, numpy as np
from models import *
from dataset import *
from visualizer import *
from tqdm import tqdm
from typing import *
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_optimizer import Lamb
from collections import defaultdict

import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

from visualizer import *
import math
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore")

mmap = {'mmap': True} if torch.__version__ >= '2' else {}

def save(file_name, model, optimizer, scheduler, epoch, args):
    os.makedirs(os.path.dirname(file_name), exist_ok=True)
    torch.save(dict(
        args = args,

        **({'initializer': model.initializer.__class__.__name__} if model.initializer else {}),
        **({'encoder': model.encoder.__class__.__name__} if model.encoder else {}),
        **({'encoder_aggregator': model.encoder_aggregator.__class__.__name__} if model.encoder_aggregator else {}),
        **({'aggregator': model.aggregator.__class__.__name__} if model.aggregator else {}),
        **({'evaluator': model.evaluator.__class__.__name__} if model.evaluator else {}),

        **({'initializer_args': with_args} if (with_args:=getattr(model.initializer, '_with_args', None)) else {}),
        **({'encoder_args': with_args} if (with_args:=getattr(model.encoder, '_with_args', None)) else {}),
        **({'encoder_aggregator_args': with_args} if (with_args:=getattr(model.encoder_aggregator, '_with_args', None)) else {}),
        **({'aggregator_args': with_args} if (with_args:=getattr(model.aggregator, '_with_args', None)) else {}),
        **({'evaluator_args': with_args} if (with_args:=getattr(model.evaluator, '_with_args', None)) else {}),
        
        model_state_dict = model.state_dict(),
        optimizer_state_dict = optimizer.state_dict(),
        scheduler_state_dict = scheduler.state_dict(),
        epoch = epoch,
        rng_state = 
            {'torch': torch.get_rng_state(),
             'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             'numpy': np.random.get_state(),
             'python': random.getstate()}
    ), file_name)

def train_one_epoch(model, train_loader, optimizer, device):
    running_loss, named_loss = 0.0, defaultdict(float)
    epoch = tqdm(train_loader)
    for i, batch in enumerate(epoch):
        batch.to(device)
        optimizer.zero_grad()
        loss, loss_dict = model(batch)
        running_loss += loss.item()
        for k, v in loss_dict.items(): named_loss[k] += v.item()
        epoch.set_postfix(dict(avg_loss=running_loss / (i + 1), 
                               loss=loss.item(), 
                               **{k:v.item() for k,v in loss_dict.items()}))
        loss.backward()
        optimizer.step()
    return running_loss / len(train_loader), {k:v / len(train_loader) for k, v in named_loss.items()}

@torch.inference_mode()
def evaluate_one_epoch(model, val_loader, device):
    running_loss, named_loss = 0.0, defaultdict(float)
    epoch = tqdm(val_loader)
    for i, batch in enumerate(epoch):
        batch.to(device)
        loss, loss_dict = model(batch)
        running_loss += loss.item()
        for k, v in loss_dict.items(): named_loss[k] += v.item()
        epoch.set_postfix(dict(avg_loss=running_loss / (i + 1), 
                               loss=loss.item(), 
                               **{k:v.item() for k,v in loss_dict.items()}))
    return running_loss / len(val_loader), {k:v / len(val_loader) for k, v in named_loss.items()}
                                              
def init_wandb(model, args):
    if model.initializer: initializer = model.initializer.__class__.__name__ + (f' with ' + ', '.join(f'{k}={v!r}' for k,v in with_args.items()) if (with_args:=getattr(model.initializer, '_with_args', {})) else '')
    if model.encoder: encoder = model.encoder.__class__.__name__ + (f' with ' + ', '.join(f'{k}={v!r}' for k,v in with_args.items()) if (with_args:=getattr(model.encoder, '_with_args', {})) else '')
    if model.encoder_aggregator: encoder_aggregator = model.encoder_aggregator.__class__.__name__ + (f' with ' + ', '.join(f'{k}={v!r}' for k,v in with_args.items()) if (with_args:=getattr(model.encoder_aggregator, '_with_args', {})) else '')
    if model.aggregator: aggregator = model.aggregator.__class__.__name__ + (f' with ' + ', '.join(f'{k}={v!r}' for k,v in with_args.items()) if (with_args:=getattr(model.aggregator, '_with_args', {})) else '')
    if model.evaluator: evaluator = model.evaluator.__class__.__name__ + (f' with ' + ', '.join(f'{k}={v!r}' for k,v in with_args.items()) if (with_args:=getattr(model.evaluator, '_with_args', {})) else '')

    if args['wandb']: 
        run_name = model.__class__.__name__ if args['run_name'] is None else args['run_name']
        wandb.init(project=args['project'], name=run_name)
        wandb.config.dataset = os.path.basename(args['data_directory'])
        if model.initializer: wandb.config.initializer = initializer
        if model.encoder: wandb.config.encoder = encoder
        if model.encoder_aggregator: wandb.config.encoder_aggregator = encoder_aggregator
        if model.aggregator: wandb.config.aggregator = aggregator
        if model.evaluator: wandb.config.evaluator = evaluator

    print('==================================================')
    print("\033[1mMODEL\033[0m")
    if model.initializer: print(f'Initializer: {initializer}')
    if model.encoder: print(f'Encoder: {encoder}')
    if model.encoder_aggregator: print(f'Encoder Aggregator: {encoder_aggregator}')
    if model.aggregator: print(f'Aggregator: {aggregator}')
    if model.evaluator: print(f'Evaluator: {evaluator}')
    print()
    print("\033[1mSETTINGS\033[0m")
    for arg, value in args.items(): print(f'{arg}: {value}')
    print('==================================================')

def visualize_embedding(model, out_dir, epoch):
    model.eval()
    os.makedirs(out_dir, exist_ok=True)
    device = model.device
    N = 1000 # parameter, changeable

    # used to rotate a methyl group along the C-C axis
    def rot(point, axis1, axis2, angle):
        axis = (axis1 - axis2) / torch.linalg.norm(axis1 - axis2)
        point = point - axis1
        return point * math.cos(angle) + torch.cross(axis.unsqueeze(0), point, 1) * math.sin(angle) \
                + axis * (point @ axis).unsqueeze(1) * (1 - math.cos(angle))
    
    single_ethane = MoleculeDataset('data/aimnet/ethane', preload=True)[0]

    coord = single_ethane.coord
    numbers = single_ethane.numbers
    charge = single_ethane.charge
    rotations = coord.unsqueeze(0).repeat(N, 1, 1)
    for i, c in enumerate(rotations):
        c[[0,2,3,4]] = rot(c[[0,2,3,4]], c[0], c[1], 2 * torch.pi * i / N)
    
    rot_batch = MoleculeBatch.from_data_list([MoleculeData(coord=rotations[i], numbers=numbers, charge=charge) for i in range(N)])
    rot_batch.to(device)
    multi_embed, att_embed = model.encode(rot_batch)
    multi_embed = multi_embed.cpu().numpy()
    att_embed = att_embed.cpu().numpy()
    pred = model.predict(rot_batch).cpu().numpy()

    multi_tsne = compute_tsne(multi_embed)
    multi_pca = compute_pca(multi_embed)
    att_tsne = compute_tsne(att_embed)
    att_pca = compute_pca(att_embed)

    fig, axs = plt.subplots(2, 2, figsize=(10,8))
    ((ax1, ax2), (ax3, ax4)) = axs
    sc = ax1.scatter(multi_tsne[:,0],multi_tsne[:,1],c=abs(360 * np.arange(N) / N % 120 - 60), s=10)
    ax2.scatter(multi_pca[:,0],multi_pca[:,1],c=abs(360 * np.arange(N) / N % 120 - 60), s=10)
    ax3.scatter(att_tsne[:,0],att_tsne[:,1],c=abs(360 * np.arange(N) / N % 120 - 60), s=10)
    ax4.scatter(att_pca[:,0],att_pca[:,1],c=abs(360 * np.arange(N) / N % 120 - 60), s=10)
    fig.colorbar(sc, ax=axs, label="Degrees")
    fig.suptitle('Ethane C-C Rotation Molecular Embeddings')
    ax1.set_title("Multi Pool Embedding tSNE")
    ax2.set_title("Multi Pool Embedding PCA")
    ax3.set_title("Attention Pool Embedding tSNE")
    ax4.set_title("Attention Pool Embedding PCA")
    fig.savefig(os.path.join(out_dir, f"ethane_{epoch}.png"))

    plt.figure(figsize=(6, 6))
    plt.scatter(360 * np.arange(N) / N, pred[:])
    plt.grid(True)
    plt.title('Ethane Angle (deg) vs. Predicted Relative Energy (eV)')
    plt.xlabel('Angle (deg)')
    plt.ylabel('Predicted Relative Energy (eV)')
    plt.savefig(os.path.join(out_dir, f"energy_{epoch}.png"))

    small_cmap = {'ethane':'red','ethanol':'orange','propane':'yellow','1-propanol':'green','2-propanol':'blue','butane':'purple','1-butanol':'pink','2-butanol':'brown','isobutanol':'black'}
    large_cmap = {'methane':'#cccccc','ethane':'#aaaaaa','propane':'#888888','butane':'#666666','isobutane':'#444444','methanol':'#ffcccc','ethanol':'#ff9999','1-propanol':'#ff6666','2-propanol':'#ff3333','1-butanol':'#cc0000','2-butanol':'#990000','acetone':'#66cccc','butanone':'#339999','formaldehyde':'#ccccff','acetaldehyde':'#9999ff','benzaldehyde':'#b380ff','acetic acid':'#ccffcc','propanoic acid':'#99ff99','butanoic acid':'#66ff66','benzoic acid':'#99cc99','methylamine':'#ffcc99','ethylamine':'#ffb266','dimethylamine':'#ff9933','aniline':'#ff99cc','acetamide':'#996633','formamide':'#cc9966','urea':'#663300','benzene':'#cc99ff','toluene':'#b266ff','xylene':'#9933ff','styrene':'#cc66ff','chlorobenzene':'#ccff66','bromobenzene':'#ff6666','chloromethane':'#99ff66','chloroethane':'#66ff66','bromomethane':'#ff6666','bromoethane':'#ff3333','acetyl chloride':'#99cc66','benzoyl chloride':'#9966cc','methyl acetate':'#ff66ff','ethyl acetate':'#ff33ff','vinyl acetate':'#cc00cc','cyclopentanone':'#009999','cyclohexanone':'#006666','cyclopentane':'#555555','cyclohexane':'#333333','ethyne':'#ffff66','propene':'#ffff33','1-butene':'#ffff00','2-butene':'#cccc00','1,1-dibromoethane':'#ff4d4d','1,2-dibromoethane':'#ff3333','1,2-dibromobenzene':'#cc66cc','1,3-dibromobenzene':'#b359b3','1,4-dibromobenzene':'#993399','dimethyl ether':'#66ffff','diethyl ether':'#33ffff','phenol':'#ff33cc','thiophenol':'#ffcc33','pyridine':'#3366ff','2-methylpyridine':'#3355cc','3-methylpyridine':'#334499','4-methylpyridine':'#333366','furan':'#ccff99','2-methylfuran':'#99ff66','3-methylfuran':'#66ff33'}

    small = MoleculeDataset("data/aimnet/conformers", preload=True)
    large = MoleculeDataset("data/aimnet/fn_groups", preload=True)

    multi_small, att_small = model.encode(small.batch().to(device))
    multi_large, att_large = model.encode(large.batch().to(device))

    multi_small = compute_tsne(multi_small.cpu().numpy(), 0)
    att_small = compute_tsne(att_small.cpu().numpy(), 0)
    multi_large = compute_tsne(multi_large.cpu().numpy(), 0)
    att_large = compute_tsne(att_large.cpu().numpy(), 0)

    small_colors = np.array([small_cmap[x] for x in small.section_id.keys()])[small.section.numpy()]
    large_colors = np.array([large_cmap[x] for x in large.section_id.keys()])[large.section.numpy()]

    small_energy = small.energy.cpu().numpy()
    large_energy = large.energy.cpu().numpy()

    fig, axs = plt.subplots(2, 2, figsize=(10,8))
    ((ax1, ax2), (ax3, ax4)) = axs
    ax1.scatter(multi_small[:,0],multi_small[:,1],1,small_colors)
    sc = ax2.scatter(multi_small[:,0],multi_small[:,1],1,small_energy)
    ax3.scatter(att_small[:,0],att_small[:,1],1,small_colors)
    ax4.scatter(att_small[:,0],att_small[:,1],1,small_energy)
    fig.colorbar(sc, ax=axs, label='Energy (eV)')

    fig.suptitle('Small Conformers Molecular Embedding tSNE')
    ax1.set_title("Multi Pool Embedding by Type")
    ax2.set_title("Multi Pool Embedding by Energy")
    ax3.set_title("Attention Pool Embedding by Type")
    ax4.set_title("Attention Pool Embedding by Energy")
    fig.savefig(os.path.join(out_dir, f"small_conformers_{epoch}.png"))

    fig, axs = plt.subplots(2, 2, figsize=(10,8))
    ((ax1, ax2), (ax3, ax4)) = axs
    ax1.scatter(multi_large[:,0],multi_large[:,1],1,large_colors)
    sc = ax2.scatter(multi_large[:,0],multi_large[:,1],1,large_energy)
    ax3.scatter(att_large[:,0],att_large[:,1],1,large_colors)
    ax4.scatter(att_large[:,0],att_large[:,1],1,large_energy)
    fig.colorbar(sc, ax=axs, label='Energy (eV)')

    fig.suptitle('Large Conformers Molecular Embedding tSNE')
    ax1.set_title("Multi Pool Embedding by Type")
    ax2.set_title("Multi Pool Embedding by Energy")
    ax3.set_title("Attention Pool Embedding by Type")
    ax4.set_title("Attention Pool Embedding by Energy")
    plt.savefig(os.path.join(out_dir, f"large_conformers_{epoch}.png"))
    
    model.train()


def train(model, train_loader, val_loader, optimizer, scheduler, args, rank=None):
    if not rank: init_wandb(model if rank is None else model.module, args)
    best_loss = 1e10
    for epoch in range(args['num_epochs']):
        if not rank: print(f"Epoch {epoch + 1} of {args['num_epochs']}")
        if rank is not None:
            train_loader.sampler.set_epoch(epoch)
            val_loader.sampler.set_epoch(epoch)
        train_loss, train_loss_dict = train_one_epoch(model, train_loader, optimizer, args['device'])
        val_loss, val_loss_dict = evaluate_one_epoch(model, val_loader, args['device'])

        if not rank and args['save_every'] > 0 and epoch % args['save_every'] == 0:
            save(os.path.join(args['save_every_out'], f'model_{epoch}.pt'), 
                 model if rank is None else model.module, optimizer, scheduler, epoch, args)

        if not rank and args['visualize_every'] > 0 and epoch % args['visualize_every'] == 0:
            visualize_embedding(model, args['visualize_out'], epoch)

        if not rank and val_loss < best_loss:
            best_loss = val_loss
            if args['save_best'] is not None:
                save(args['save_best'], model if rank is None else model.module, optimizer, scheduler, epoch, args)
                if args['wandb']: wandb.save(args['save_best'])

        scheduler.step(val_loss)

        if not rank:
            print(f"Train Loss: {train_loss:.4f}, "
                f"Validation Loss: {val_loss:.4f}, "
                f"Current LR: {optimizer.param_groups[0]['lr']}")
            if args['wandb']: 
                wandb.log(dict(
                    train_loss=train_loss, 
                    val_loss=val_loss,
                    best_val_loss=best_loss,
                    lr=optimizer.param_groups[0]['lr'],
                    **{f'train_{k}':v for k, v in train_loss_dict.items()},
                    **{f'val_{k}':v for k, v in val_loss_dict.items()}
                ))

        if optimizer.param_groups[0]['lr'] < args['early_stop_lr']:
            if not rank: print("Stopping early, learning rate below threshold.")
            break

    if not rank and args['save_last'] is not None:
        save(args['save_last'], model, optimizer, scheduler, epoch, args)
        if args['wandb']: wandb.save(args['save_last'])

def ddp_setup(rank: int, world_size: int):
   """
   Args:
       rank: Unique identifier of each process
       world_size: Total number of processes
   """
   os.environ["MASTER_ADDR"] = "localhost"
   os.environ["MASTER_PORT"] = "12355"
   torch.cuda.set_device(rank)
   init_process_group(backend="nccl", rank=rank, world_size=world_size)

def parse_args(args: dict | None = None):
    '''
        Parse command-line arguments.

        Args:
            args (dict, optional): Arguments to be combined with command-line arguments.

        Returns:
            args (dict): Output arguments combining command-line, input, loaded, and default arguments.
    '''
    arg_options = dict(
        # Data Arguments
        load_file =                dict(type=str,   persistence='reset',                                          help='Path to previously saved run to load in. Stored arg_options will be used unless additional arg_options are included.'),
        data_directory =           dict(type=str,   persistence='keep',                                           help='Path to directory storing train, val, and test sets. Required unless load_file is provided.'),
        
        # Model Arguments
        atom_embedding_size =      dict(type=int,   persistence='fixed', default=256,                             help='Embedding size of each atom/node in molecules. Default: 256'),
        bond_embedding_size =      dict(type=int,   persistence='fixed', default=1,                               help='Embedding size of each bond/edge in molecules. Default: 1'),
        molecular_embedding_size = dict(type=int,   persistence='fixed', default=1024,                            help='Output embedding size of a molecule. Default: 1024'),
        label_size =               dict(type=int,   persistence='fixed', default=10,                              help='Number of labels to predict to calculate loss. Default: 10'),
        num_transformer_layers =   dict(type=int,   persistence='fixed', default=4,                               help='Number of transformer layers in a transformer model. Default: 4'),
        num_attention_heads =      dict(type=int,   persistence='fixed', default=4,                               help='Number of attention heads in a transformer model. Default: 4'),
        num_groups =               dict(type=int,   persistence='fixed', default=64,                              help='Number of groups to attend to in a GroupAttention layer. Default: 64'),
        num_virtual_nodes =        dict(type=int,   persistence='fixed', default=8,                               help='Number of virtual nodes used in an AttentionPool layer. Default: 8'),
        dropout_rate =             dict(type=float, persistence='keep',  default=0.1,                             help='Dropout rate used in transformers. Default: 0.1'),
        batch_norm =               dict(type=bool,  persistence='fixed', default=False,                           help='Whether to use batch normalization. Default: False'),
        max_dist =                 dict(type=float, persistence='keep',  default=6.0,                             help='Maximum distance between two atoms in a point cloud to add an edge. Default: 6.0'),
        max_edges =                dict(type=int,   persistence='keep',  default=6,                               help='Maximum number of edges to add to each atom in a point cloud. Default: 6'),
        
        # Training Arguments
        batch_size =               dict(type=int,   persistence='keep',  default=512,                             help='Batch size to use during training. Default: 512'),
        num_workers =              dict(type=int,   persistence='keep',  default=4,                               help='Number of subprocesses to use when loading batches from the dataset. If set to 0, the main process will be used. Default: 4'),
        device =                   dict(type=str,   persistence='reset', default='cuda:0',                        help='Device to use for training. Use "multigpu" to run multi-gpu processing. Default: cuda:0'),
        lr =                       dict(type=float, persistence='keep',  default=0.001,                           help='Initial learning rate used in the optimizer. Default: 0.001'),
        num_epochs =               dict(type=int,   persistence='keep',  default=100,                             help='Number of epochs to run. Default: 100'),
        early_stop_lr =            dict(type=float, persistence='keep',  default=1e-8,                            help='Learning rate to stop the run at. Default: 1e-8'),
        save_best =                dict(type=str,   persistence='reset',                                          help='Path to save the run with the lowest validation loss. To use default, use "". Default: Do not save'),
        save_last =                dict(type=str,   persistence='reset',                                          help='Path to save the last run. To use default, use "". Default: Do not save'),
        save_every =               dict(type=int,   persistence='reset', default=-1,                              help='Number of epochs to run between each save. To never save, use -1. Default: -1'),
        save_every_out =           dict(type=str,   persistence='reset',                                          help='Path to output directory of saves. Required if save_every > 0.'),
        wandb =                    dict(type=bool,  persistence='reset', default=True,                            help='Whether to use wandb to track progress. Default: True'),
        run_name =                 dict(type=str,   persistence='keep',                                           help='Name to use for wandb. To use default, use "". Default: Name of model'),
        project =                  dict(type=str,   persistence='keep',  default="Contrastive-Encoder-Fullsize",  help='Name of the wandb project to use. Default: "Contrastive-Encoder-Fullsize"'),
        preload =                  dict(type=bool,  persistence='keep',  default=False,                           help='Whether to preload dataset data. Only use if torch.load(mmap=True) is unavailable in torch versions < 2. Default: False'),
        
        # Visualizer Arguments
        visualize_every =          dict(type=int,   persistence='keep',  default=-1,                              help='Number of epochs to run between each visualization step. To never run visualization, use -1. Default: -1'),
        visualize_out =            dict(type=str,   persistence='keep',                                           help='Path to output directory of visualization. Required if visualize_every > 0.'),
    )

    parser = argparse.ArgumentParser()
    for arg_name, arg_option in arg_options.items():
        if arg_option['type'] == bool:
            group = parser.add_mutually_exclusive_group()
            group.add_argument(f'--no_{arg_name}', dest=arg_name, action='store_false', default=None, help=arg_option.get('help', None))
            group.add_argument(f'--{arg_name}', dest=arg_name, action='store_true', default=None, help=arg_option.get('help', None))
        else: parser.add_argument(f'--{arg_name}', type=arg_option['type'], default=None, help=arg_option.get('help', None))
    if args is None: args = vars(parser.parse_args())
    else: args = {k:(args.get(k, None) if v is None else v) for k,v in vars(parser.parse_args()).items()}
    
    if args['load_file'] is None: old_args = None
    else: old_args = torch.load(args['load_file'], map_location='cpu', **mmap, weights_only=False)['args']

    # new_arg load_old persistence      result
    # None    False    reset        ->  default
    # None    False    keep         ->  default
    # None    False    fixed        ->  default
    # None    True     reset        ->  default
    # None    True     keep         ->  old_arg
    # None    True     fixed        ->  old_arg
    # Value   False    reset        ->  new_arg
    # Value   False    keep         ->  new_arg
    # Value   False    fixed        ->  new_arg
    # Value   True     reset        ->  new_arg
    # Value   True     keep         ->  new_arg
    # Value   True     fixed        ->  error if new_arg ≠ old_arg

    for arg_name, arg_option in arg_options.items():
        if args[arg_name] is None:
            if old_args is None or arg_name not in old_args or arg_option['persistence'] == 'reset':
                args[arg_name] = arg_option.get('default', None)
            else: args[arg_name] = old_args[arg_name]
        elif old_args is not None and arg_option['persistence'] == 'fixed' and args[arg_name] != old_args[arg_name]: 
            parser.error(f"{arg_name} is a fixed argument and cannot be changed from the load file. Stored value: {old_args[arg_name]}")
        if arg_option['type'] == str and args[arg_name] == '': args[arg_name] = None

    if args['data_directory'] is None: parser.error("Data directory is required.")

    if args['save_every'] > 0:
        if args['save_every_out'] is None: parser.error("Save output directory name required for saving every `save_every` epochs.")

    if args['visualize_every'] > 0:
        if args['visualize_out'] is None: parser.error("Visualizer output directory name required for visualizing.")
        
    return args

def _main(rank, world_size, args, model_fn):
    if rank is not None:
        ddp_setup(rank, world_size)
        args['device'] = rank

    if args['load_file'] is not None:
        checkpoint = torch.load(args['load_file'], weights_only=False)
        if 'rng_state' in checkpoint: # temporary for old save files
            torch.set_rng_state(checkpoint['rng_state']['torch'])
            if torch.cuda.is_available() and checkpoint['rng_state']['cuda'] is not None:
                torch.cuda.set_rng_state_all(checkpoint['rng_state']['cuda'])
            np.random.set_state(checkpoint['rng_state']['numpy'])
            random.setstate(checkpoint['rng_state']['python'])
        model = EncoderModel.load_model(args['load_file'])
    else: model = model_fn(args).to(args['device'])

    if getattr(model, 'initializer', None) is None: dataset = InitializedMoleculeDataset(args['data_directory'], preload=args['preload'])
    else: dataset = MoleculeDataset(args['data_directory'], preload=args['preload'])
    train_dataset, val_dataset = random_split(dataset, [0.95, 0.05])

    train_loader = DataLoader(train_dataset,
                              batch_size=args['batch_size'],
                              collate_fn=collate_fn,
                              shuffle=rank is None,
                              sampler=DistributedSampler(train_dataset) if rank is not None else None,
                              num_workers=args['num_workers'],
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, 
                            batch_size=args['batch_size'],
                            collate_fn=collate_fn,
                            shuffle=rank is None,
                            sampler=DistributedSampler(train_dataset) if rank is not None else None,
                            num_workers=args['num_workers'],
                            pin_memory=True)

    if rank is not None: model = DDP(model, device_ids=[rank])

    optimizer = Lamb(model.parameters(), lr=args['lr'])
    scheduler = ReduceLROnPlateau(optimizer, patience=10, factor=0.5) # changed to 10

    if args['load_file'] is not None:
        if rank is None: model.load_state_dict(checkpoint['model_state_dict'])
        else: model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # visualize_embedding(model, args['visualize_out'], 0)

    train(model, train_loader, val_loader, optimizer, scheduler, args)
    if rank is not None: destroy_process_group()

def main(args: dict, model_fn: Type[EncoderModel] | Callable[[dict], EncoderModel] | None = None):
    '''
    Main function to set up and begin training.

    Args:
        args (dict): Model arguments. See `parse_args()`.
        model_fn (Type[EncoderModel], Callable[[dict], EncoderModel], optional): Callable object or function that defines an `EncoderModel` given arguments. Ignored if `load_file` is defined in arguments.

    '''
    if args['device'] == 'multigpu':
        world_size = torch.cuda.device_count()
        print('GPUs:', world_size)
        mp.spawn(_main, args=(world_size, args, model_fn), nprocs=world_size)
    else: _main(None, None, args, model_fn)