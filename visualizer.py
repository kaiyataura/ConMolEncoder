from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

import numpy as np
import plotly.graph_objects as go
from dataset import *
import py3Dmol
from torch_geometric.data import Batch
from IPython.display import display
import ipywidgets as widgets
from ipyevents import Event


element_settings = {
    'H':  {'number': 1,  'color': 'lightgray',   'radius': 0.15},
    'C':  {'number': 6,  'color': 'gray',        'radius': 0.2},
    'N':  {'number': 7,  'color': 'blue',        'radius': 0.25},
    'O':  {'number': 8,  'color': 'red',         'radius': 0.25},
    'Si': {'number': 14, 'color': 'purple',      'radius': 0.25},
    'S':  {'number': 16, 'color': 'orange',      'radius': 0.25},
    'Cl': {'number': 17, 'color': 'green',       'radius': 0.3},
    'Br': {'number': 35, 'color': 'brown',       'radius': 0.3},
    'I':  {'number': 53, 'color': 'purple',      'radius': 0.35},
}

elem_numbers = np.array(list(d['number'] for d in element_settings.values()))  # id -> number
elem_id = np.full(max(elem_numbers) + 1, -1, dtype=int)
elem_id[elem_numbers] = np.arange(len(elem_numbers))                         # number -> id
elem_names = np.array(list(element_settings.keys()))                           # id -> name
elem_colors = np.array([d['color'] for d in element_settings.values()])        # id -> color
elem_sizes = np.array([d['radius'] for d in element_settings.values()])        # id -> radius

def compute_tsne(x, seed=None):
    tsne = TSNE(n_components=2, learning_rate='auto',
                init='random', perplexity=30, random_state=None).fit_transform(x)
    return tsne

def compute_pca(x, norm: bool=True, pcs=2):
    if norm: x = StandardScaler().fit_transform(x)
    pca = PCA(n_components=pcs).fit_transform(x)
    return pca

def show_molecule(data: MoleculeData, highlight_idx=None, show_idx=False):
    view = py3Dmol.view(width=400, height=500)

    for i, ((x,y,z), n) in enumerate(zip(data.coord, data.numbers)):
        center = {'x': x.item(), 'y': y.item(), 'z': z.item()}
        elem = element_settings[elem_names[elem_id[n.item()]]]
        color = elem['color']
        radius = elem['radius']
        if i == highlight_idx: view.addSphere({'center': center, 'radius': radius + 0.1, 'color': 'yellow', 'opacity': 0.5})
        view.addSphere({'center': center, 'radius': radius, 'color': color, 'opacity': 1.0})
        if show_idx:
            label_pos = {'x': x.item(), 'y': y.item(), 'z': z.item() + radius + 0.2}
            view.addLabel(str(i), {'position': label_pos, 'backgroundColor': 'white', 'fontColor': 'black', 'fontSize': 12})

    view.zoomTo()
    view.show()

def visualize(
    atom_data: np.ndarray | None = None,
    molecule_data: np.ndarray | None = None,
    color_by: np.ndarray | None = None,               # shape (N,), categorical (str/int) or continuous (float) for categorical
    color_map: dict = None,             
    size: float = 8,                    
    batch: Batch = None,                # optional PyG Batch for atom→molecule grouping
    title: str = '',                    
    xlabel: str = '',                   
    ylabel: str = '',                   
    clabel: str = ''                    
):
    assert (atom_data is None) ^ (molecule_data is None), "Exactly one of `atom_data` or `molecule_data` must be defined"
    is_atomwise = atom_data is not None
    data = atom_data if is_atomwise else molecule_data
    x, y = data[:, 0], data[:, 1]

    if color_by is not None:
        if is_atomwise: assert len(atom_data) == len(color_by), "Length of `atom_data` must match length of `color_by`"
        else: assert len(molecule_data) == len(color_by), "Length of `molecule_data` must match length of `color_by`"

    is_continuous = np.issubdtype(color_by.dtype, np.floating)
    assert is_continuous or color_map is not None, "`color_map` must be defined for categorical color values." # Temporary until automatic coloring is implemented

    # Set up display figure
    fig = go.FigureWidget(layout=dict(
        title=title,
        xaxis=dict(title=xlabel),
        yaxis=dict(title=ylabel),
        legend=dict(itemsizing='constant'),
        height=500,
        width=600
    ))

    def plot(mask, color=None):
        indices = np.nonzero(mask)[0]
        scatter = go.Scatter(
            x=x[mask], y=y[mask],
            mode='markers',
            marker=dict(
                size=size,
                color=color if is_continuous else color_map[color],
                colorscale='Viridis' if is_continuous else None,
                showscale=is_continuous,
                colorbar=dict(title=clabel) if is_continuous else None
            ),
            name=clabel if is_continuous else str(color),
            customdata=indices,
            hovertext=[(f'{clabel}: ' if clabel else '') + f'{color_by[i]}<br>'
                       + (f'Atom ID: {i}<br>' if is_atomwise else f'Molecule ID: {i}<br>') for i in indices]
        )
        fig.add_trace(scatter)

    if not is_continuous: 
        for c in np.unique(color_by): plot(color_by == c, c)
    else: plot(np.ones(len(data), bool), color_by)

    if batch is None:
        display(fig)
        return

    tsne_out = widgets.Output()
    mol_out  = widgets.Output()

    with tsne_out:
        display(fig)

    def _show_mol(i):
        mol_idx = batch.batch[i] if is_atomwise else i
        atom_idx = i - batch.ptr[mol_idx].item() if is_atomwise else None
        with mol_out:
            mol_out.clear_output(wait=True)
            show_molecule(batch[mol_idx], atom_idx)

    lock = [False]
    
    def on_hover(trace, points, state):
        if lock[0] or not points.point_inds: return
        _show_mol(trace.customdata[points.point_inds[0]])

    def on_click(trace, points, state):
        if not points.point_inds: return
        lock[0] = not lock[0]

    def handle_keydown(event_data):
        if event_data['key'] == 'Escape': lock[0] = False

    event = Event(source=fig, watched_events=['keydown'])
    event.on_dom_event(handle_keydown)

    for tr in fig.data:
        tr.on_hover(on_hover)
        tr.on_click(on_click)

    return widgets.HBox([tsne_out, mol_out])