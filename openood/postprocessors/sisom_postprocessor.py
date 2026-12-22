import math
from itertools import product
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .base_postprocessor import BasePostprocessor
from .info import num_classes_dict


def energy_score(logits):
    """Negative free energy of the logits (lower means more ID-like)."""
    return -torch.logsumexp(logits, dim=1)


def kl_gradient(activation, logits):
    """Gradient of KL(uniform || softmax(logits)) for a layer activation.

    Follows https://github.com/deeplearning-wisc/gradnorm_ood.
    """
    targets = torch.ones_like(logits) / logits.shape[-1]
    loss = torch.sum(-targets * torch.log_softmax(logits, dim=-1), dim=-1)
    return torch.autograd.grad(loss.sum(), activation, retain_graph=True)[0]


def extract_states(net, data, sigmoid_alpha):
    """Compute the gradient-weighted neuron states used by SISOM.

    For every selected layer the channel-wise mean activation is multiplied
    with the channel-wise mean KL gradient and squashed by a sigmoid whose
    steepness is given per layer.

    Args:
        net (nn.Module): classifier whose sub-modules are named as the keys
            of ``sigmoid_alpha`` (e.g. ``layer1`` or ``avgpool`` of a ResNet).
        data (torch.Tensor): input batch.
        sigmoid_alpha (dict): layer name -> sigmoid steepness. The states of
            the layers are concatenated in the order of this dict.

    Returns:
        states (torch.Tensor): [batch_size, num_neurons]
        logits (torch.Tensor): [batch_size, num_classes]
    """
    outputs = {}

    def save_output(name):
        def hook(module, inputs, output):
            outputs[name] = output

        return hook

    hooks = []
    for name in sigmoid_alpha:
        if not hasattr(net, name):
            raise ValueError(f'The network has no sub-module named {name}.')
        hooks.append(
            getattr(net, name).register_forward_hook(save_output(name)))

    try:
        with torch.enable_grad():
            logits = net(data)
            states = []
            for name, alpha in sigmoid_alpha.items():
                output = outputs[name]
                grad = kl_gradient(output, logits)
                state = output.mean((2, 3)) * grad.mean((2, 3))
                states.append(1 / (1 + torch.exp(-alpha * state)))
    finally:
        for hook in hooks:
            hook.remove()

    return torch.cat(states, dim=1).detach(), logits.detach()


def radius_graph_selection(feats,
                           labels,
                           subset_size,
                           radius,
                           num_classes,
                           device,
                           batch_size=500):
    """Class-balanced greedy selection of representative samples.

    For every class a directed graph is built in which two samples are
    connected if their feature distance is below ``radius``. Samples are then
    picked greedily by the number of not yet covered neighbours, as proposed
    for ProbCover (Yehuda et al., NeurIPS 2022).

    Args:
        feats (torch.Tensor): [num_samples, feature_dim]
        labels (torch.Tensor): [num_samples]
        subset_size (int): total number of samples to select.
        radius (float): distance below which two samples are connected.
        num_classes (int): number of classes, defines the quota per class.
        device (torch.device): device used for the distance computation.
        batch_size (int): number of source samples per distance computation.

    Returns:
        np.ndarray: indices of the selected samples. Fewer than
            ``subset_size`` if a class is fully covered before its quota is
            reached.
    """
    quota = math.ceil(subset_size / num_classes)
    selected = []
    for label in torch.unique(labels):
        indices = (labels == label).nonzero().flatten()
        class_feats = feats[indices].to(device)

        sources, targets = [], []
        for start in range(0, len(class_feats), batch_size):
            batch = class_feats[start:start + batch_size]
            source, target = (torch.cdist(batch, class_feats) <
                              radius).nonzero().T
            sources.append(source.cpu() + start)
            targets.append(target.cpu())
        sources = torch.cat(sources).numpy()
        targets = torch.cat(targets).numpy()

        for _ in range(quota):
            degrees = np.bincount(sources, minlength=len(indices))
            pick = degrees.argmax()
            if degrees[pick] == 0:
                # every sample of the class is already covered
                break
            covered = targets[sources == pick]
            keep = ~np.isin(targets, covered)
            sources, targets = sources[keep], targets[keep]
            selected.append(int(indices[pick]))

    return np.array(selected)


class DSC:
    """Distance-based Surprise Coverage.

    Stores the neuron states of a set of training samples per class. A query
    is scored by the ratio between its distance to a reference sample of the
    same class and the distance of that reference sample to the closest
    sample of any other class.

    Args:
        net (nn.Module): classifier.
        sigmoid_alpha (dict): layer name -> sigmoid steepness, see
            ``extract_states``.
        num_ref_classes (int): only the first ``num_ref_classes`` classes are
            searched for the other-class distance. ``None`` uses all classes.
    """
    def __init__(self, net, sigmoid_alpha, num_ref_classes=None):
        self.net = net
        self.sigmoid_alpha = sigmoid_alpha
        self.num_ref_classes = num_ref_classes
        self.device = next(net.parameters()).device
        self.states = {}
        self.other_class_dist = {}

    def build(self, data_loader, progress=True):
        """Collect the neuron states of all samples in ``data_loader``."""
        states = {}
        for batch in tqdm(data_loader, desc='DSC build', disable=not progress):
            data = batch['data'].to(self.device)
            label = batch['label'].to(self.device)
            state, _ = extract_states(self.net, data, self.sigmoid_alpha)
            valid = torch.isfinite(state).all(dim=1)
            for s, c in zip(state[valid], label[valid].tolist()):
                states.setdefault(c, []).append(s)
        self.states = {c: torch.stack(s) for c, s in states.items()}
        self.other_class_dist = {}

    def _other_class_distance(self, label, index):
        """Distance of a stored sample to the closest other-class sample."""
        key = (label, index)
        if key not in self.other_class_dist:
            reference = self.states[label][index]
            dists = [
                torch.linalg.norm(reference - states, dim=1).min()
                for c, states in self.states.items() if c != label and (
                    self.num_ref_classes is None or c < self.num_ref_classes)
            ]
            self.other_class_dist[key] = float(torch.stack(dists).min())
        return self.other_class_dist[key]

    def score(self, data, label=None, nearest=True):
        """Compute distance ratio and energy for a batch.

        Args:
            data (torch.Tensor): input batch.
            label (torch.Tensor): class used to pick the reference samples.
                ``None`` uses the prediction of the classifier.
            nearest (bool): use the nearest same-class sample as reference.
                ``False`` uses the second nearest, which is required when the
                queries are themselves part of the stored samples.

        Returns:
            ratio (torch.Tensor): [batch_size], float64
            energy (torch.Tensor): [batch_size], float64
            pred (torch.Tensor): [batch_size], predicted classes
        """
        state, logits = extract_states(self.net, data, self.sigmoid_alpha)
        pred = logits.argmax(dim=1)
        if label is None:
            label = pred

        ratio = []
        for s, c in zip(state, label.tolist()):
            if c not in self.states:
                ratio.append(0.0)
                continue
            dist_a = torch.linalg.norm(s - self.states[c], dim=1)
            if nearest or len(dist_a) < 2:
                index = int(torch.argmin(dist_a))
            else:
                index = int(torch.topk(dist_a, 2, largest=False)[1][1])
            dist_b = self._other_class_distance(c, index)
            ratio.append(float(dist_a[index]) / dist_b if dist_b > 0 else 1e-6)

        ratio = torch.tensor(ratio, dtype=torch.float64)
        energy = energy_score(logits).double().cpu()
        return ratio, energy, pred.cpu()


class SisomPostprocessor(BasePostprocessor):
    """SISOM and SISOMe.

    Scores a sample by the ratio between its distance to a same-class
    training sample and the distance of that training sample to the closest
    sample of another class, measured in a gradient-weighted neuron space.
    The ratio can be blended with the energy score.

    The configs ``sisom.yml`` and ``sisom_e.yml`` hold one block of
    hyperparameters per ID dataset under ``dataset_args``:

        selection: how the stored training samples are chosen:
            ``radius_graph`` (class-balanced greedy cover), ``random``
            (random subset) or ``full`` (whole training set).
        build_ratio: fraction of the training set to store.
        graph_radius: radius used by ``radius_graph``.
        nearest_reference: use the nearest (True) or the second nearest
            (False) same-class stored sample as reference.
        energy_weight: weight of the energy score in the final score.
            ``null`` uses the distance ratio only, ``auto`` uses the mean
            distance ratio of the stored samples.
        sigmoid_alpha: layer name -> sigmoid steepness of the neuron states.
        sigmoid_search: optional grid (layer name -> list of values). If
            given, the combination with the lowest mean distance ratio on the
            stored samples replaces ``sigmoid_alpha``.
    """
    def __init__(self, config):
        super().__init__(config)
        self.args = self.config.postprocessor.postprocessor_args
        dataset = self.config.dataset.name
        if dataset not in self.args.dataset_args:
            raise ValueError(
                f'No SISOM hyperparameters are configured for {dataset}. '
                'Please add a block to dataset_args in the config.')
        self.dataset_args = self.args.dataset_args[dataset]
        self.num_classes = num_classes_dict[dataset]

    def setup(self, net: nn.Module, id_loader_dict, ood_loader_dict):
        net.eval()
        # the given loader may be shuffled, so the training set is always
        # read in its original order
        train_loader = id_loader_dict['train']
        loader_kwargs = {
            'batch_size': train_loader.batch_size,
            'shuffle': False,
            'num_workers': train_loader.num_workers
        }
        train_set = train_loader.dataset
        indices = self.select_subset(net, DataLoader(train_set,
                                                     **loader_kwargs))
        loader = DataLoader(Subset(train_set, indices), **loader_kwargs)

        sigmoid_alpha = dict(self.dataset_args.sigmoid_alpha)
        sigmoid_search = self.dataset_args.get('sigmoid_search', None)
        if sigmoid_search:
            sigmoid_alpha = self.search_sigmoid_alpha(net, loader,
                                                      dict(sigmoid_search))

        self.dsc = DSC(net, sigmoid_alpha, self.args.num_ref_classes)
        self.dsc.build(loader)
        ratio, energy = self.train_statistics(self.dsc, loader)
        self.ratio_mean, self.ratio_std = ratio.mean(), ratio.std()
        self.energy_mean, self.energy_std = energy.mean(), energy.std()

        self.energy_weight = self.dataset_args.energy_weight
        if self.energy_weight == 'auto':
            self.energy_weight = float(self.ratio_mean.clamp(0, 1))

    def select_subset(self, net, train_loader):
        """Choose the training samples that are stored for the scoring."""
        num_samples = len(train_loader.dataset)
        subset_size = int(self.dataset_args.build_ratio * num_samples)
        selection = self.dataset_args.selection
        if selection == 'full':
            return list(range(num_samples))
        if selection == 'random':
            generator = torch.Generator().manual_seed(0)
            return torch.randperm(num_samples,
                                  generator=generator)[:subset_size].tolist()
        if selection == 'radius_graph':
            device = next(net.parameters()).device
            feats, labels = [], []
            with torch.no_grad():
                for batch in tqdm(train_loader, desc='SISOM features'):
                    _, feat = net(batch['data'].to(device),
                                  return_feature=True)
                    feats.append(feat.cpu())
                    labels.append(batch['label'])
            return radius_graph_selection(torch.cat(feats), torch.cat(labels),
                                          subset_size,
                                          self.dataset_args.graph_radius,
                                          self.num_classes, device).tolist()
        raise ValueError(f'Unknown selection {selection}.')

    @staticmethod
    def train_statistics(dsc, loader):
        """Distance ratio and energy of the stored samples.

        The stored samples are their own nearest neighbours, so the second
        nearest same-class sample is used as reference.
        """
        ratios, energies = [], []
        for batch in tqdm(loader, desc='SISOM statistics'):
            ratio, energy, _ = dsc.score(batch['data'].to(dsc.device),
                                         batch['label'],
                                         nearest=False)
            ratios.append(ratio)
            energies.append(energy)
        return torch.cat(ratios), torch.cat(energies)

    def search_sigmoid_alpha(self, net, loader, grid):
        """Pick the sigmoid steepness with the lowest mean distance ratio."""
        best_alpha, best_mean = None, float('inf')
        for values in product(*grid.values()):
            sigmoid_alpha = dict(zip(grid.keys(), values))
            dsc = DSC(net, sigmoid_alpha, self.args.num_ref_classes)
            dsc.build(loader, progress=False)
            ratio, _ = self.train_statistics(dsc, loader)
            if ratio.mean() < best_mean:
                best_alpha, best_mean = sigmoid_alpha, ratio.mean()
        return best_alpha

    def postprocess(self, net: nn.Module, data: Any):
        ratio, energy, pred = self.dsc.score(
            data, nearest=self.dataset_args.nearest_reference)
        score = (ratio - self.ratio_mean) / self.ratio_std
        if self.energy_weight is not None:
            energy = (energy - self.energy_mean) / self.energy_std
            score = self.energy_weight * energy + (1 -
                                                   self.energy_weight) * score
        return pred, -score
