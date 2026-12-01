import copy
import itertools
import math
import operator
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Initializing 11-Architecture Grand Benchmark Suite on: {device}')


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def match_width(builder_fn, target_params, step=1, min_w=8, max_w=160):
    best_w = min_w
    best_diff = 10**9
    for w in range(min_w, max_w + 1, step):
        try:
            m = builder_fn(w)
            diff = abs(count_params(m) - target_params)
            if diff < best_diff:
                best_diff = diff
                best_w = w
        except Exception:
            continue
    return builder_fn(best_w)


class StandardMLP(nn.Module):
    def __init__(self, in_dim, out_dim, width=48, depth=4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.head = nn.Linear(width, out_dim)

    def forward(self, x):
        h = F.gelu(self.in_proj(x))
        for layer in self.layers:
            h = F.gelu(layer(h))
        return self.head(h)


class ResNetMLP(nn.Module):
    def __init__(self, in_dim, out_dim, width=48, depth=4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(depth - 1)])
        self.head = nn.Linear(width, out_dim)

    def forward(self, x):
        h = F.gelu(self.in_proj(x))
        for layer, norm in zip(self.layers, self.norms):
            h = h + 0.5 * F.gelu(layer(norm(h)))
        return self.head(h)


class Selective8SubgroupNet(nn.Module):
    def __init__(self, in_dim, out_dim, width=48, depth=4, use_activation=False):
        super().__init__()
        assert width % 8 == 0
        self.width = width
        self.depth = depth
        self.use_activation = use_activation

        self.in_proj = nn.Linear(in_dim, width)
        self.width_layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.depth_weights = nn.ParameterList([
            nn.Parameter(torch.randn(depth - 1 - l, width) * 0.3 + 0.5)
            for l in range(depth - 1)
        ])
        self.balance_thresh = nn.ParameterList([
            nn.Parameter(torch.ones(1, width) * 0.5) for _ in range(depth - 1)
        ])
        self.stop_sharpness = nn.ParameterList([
            nn.Parameter(torch.ones(1, width) * 1.5) for _ in range(depth - 1)
        ])

        sub_size = width // 8
        pol_list, rule_list = [], []
        for g in range(8):
            pol_list.extend([1.0 if g < 4 else -1.0] * sub_size)
            rule_list.extend([g % 4] * sub_size)
        self.register_buffer('pol_mask', torch.tensor(pol_list, dtype=torch.float32).view(1, width))
        self.register_buffer('rule_mask', torch.tensor(rule_list, dtype=torch.long).view(1, width))
        self.head = nn.Linear(width, out_dim)

    def forward(self, x):
        B = x.size(0)
        buf = [self.in_proj(x)] + [torch.zeros(B, self.width, device=x.device) for _ in range(self.depth - 1)]
        for l in range(self.depth - 1):
            h = F.gelu(buf[l]) if self.use_activation else buf[l]
            mag = torch.abs(h)
            thresh = F.softplus(self.balance_thresh[l])
            alpha_a = torch.sigmoid(2.5 * (mag - thresh))
            w_mix = 0.5 * (self.pol_mask + 1.0)
            alpha = w_mix * alpha_a + (1.0 - w_mix) * (1.0 - alpha_a)

            buf[l + 1] = buf[l + 1] + self.width_layers[l](h * torch.sqrt(alpha + 1e-6))
            long_sig = h * torch.sqrt(1.0 - alpha + 1e-6)
            sharp = F.softplus(self.stop_sharpness[l]) + 0.5
            r = self.rule_mask

            for step in range(self.depth - 1 - l):
                t_l = l + 1 + step
                diff = h - buf[t_l].detach()
                g_eq = torch.exp(-sharp * (diff ** 2))
                g_lt = torch.sigmoid(sharp * (-diff))
                g_gt = torch.sigmoid(sharp * diff)
                g_all = torch.ones_like(h)
                stop_gate = torch.where(r == 0, g_eq, torch.where(r == 1, g_lt, torch.where(r == 2, g_gt, g_all)))
                buf[t_l] = buf[t_l] + long_sig * stop_gate * self.depth_weights[l][step].unsqueeze(0)
                long_sig = long_sig * (1.0 - 0.5 * stop_gate)

        out_h = F.gelu(buf[-1]) if self.use_activation else buf[-1]
        return self.head(out_h)


class ElasticConservationNet(nn.Module):
    def __init__(self, in_dim, out_dim, width=48, depth=4):
        super().__init__()
        self.width = width
        self.depth = depth
        self.in_proj = nn.Linear(in_dim, width)
        self.width_layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.depth_weights = nn.ParameterList([
            nn.Parameter(torch.randn(depth - 1 - l, width) * 0.3 + 0.5)
            for l in range(depth - 1)
        ])
        self.thresh = nn.ParameterList([nn.Parameter(torch.ones(1, width) * 0.5) for _ in range(depth - 1)])
        pol = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(width)], dtype=torch.float32).view(1, width)
        self.register_buffer('pol', pol)
        self.head = nn.Linear(width, out_dim)

    def forward(self, x):
        B = x.size(0)
        buf = [self.in_proj(x)] + [torch.zeros(B, self.width, device=x.device) for _ in range(self.depth - 1)]
        for l in range(self.depth - 1):
            h = F.gelu(buf[l])
            alpha_a = torch.sigmoid(2.5 * (torch.abs(h) - F.softplus(self.thresh[l])))
            w_mix = 0.5 * (self.pol + 1.0)
            alpha = w_mix * alpha_a + (1.0 - w_mix) * (1.0 - alpha_a)
            buf[l + 1] = buf[l + 1] + self.width_layers[l](h * torch.sqrt(alpha + 1e-6))
            d_sig = h * torch.sqrt(1.0 - alpha + 1e-6)
            for step in range(self.depth - 1 - l):
                buf[l + 1 + step] = buf[l + 1 + step] + d_sig * self.depth_weights[l][step].unsqueeze(0)
        return self.head(F.gelu(buf[-1]))


class SuperfluidHeliumNet(nn.Module):
    def __init__(self, in_dim, out_dim, width=48, depth=4):
        super().__init__()
        self.width = width
        self.depth = depth
        half = width // 2
        self.in_proj = nn.Linear(in_dim, width)
        self.layers = nn.ModuleList([nn.Linear(half, width) for _ in range(depth - 1)])
        self.visc_raw = nn.ParameterList([nn.Parameter(torch.zeros(1, width)) for _ in range(depth - 1)])
        idx = torch.arange(width, dtype=torch.float32)
        self.register_buffer('w_dist', torch.abs(idx.unsqueeze(1) - idx.unsqueeze(0)) / float(width))
        self.d_gains = nn.ParameterList([
            nn.Parameter(torch.ones(depth - 1 - l, width) * 0.5)
            for l in range(depth - 1)
        ])
        self.head = nn.Linear(width, out_dim)

    def forward(self, x):
        B = x.size(0)
        half = self.width // 2
        buf = [self.in_proj(x)] + [torch.zeros(B, self.width, device=x.device) for _ in range(self.depth - 1)]
        for l in range(self.depth - 1):
            h = F.gelu(buf[l])
            mag = torch.abs(h)
            visc = F.softplus(self.visc_raw[l]) + 0.2
            h_w, h_d = h[:, :half], h[:, half:]
            pen_w = torch.exp(-(visc[:, :half] * mag[:, :half]).unsqueeze(-1) * self.w_dist[:half, :].unsqueeze(0) * 4.0)
            w_sub = self.layers[l].weight.t().unsqueeze(0)
            buf[l + 1] = buf[l + 1] + torch.bmm(h_w.unsqueeze(1), w_sub * pen_w).squeeze(1) + self.layers[l].bias
            for step in range(self.depth - 1 - l):
                pen_d = torch.exp(-visc[:, half:] * mag[:, half:] * float(step + 1))
                buf[l + 1 + step][:, half:] = buf[l + 1 + step][:, half:] + (h_d * pen_d) * self.d_gains[l][step, half:].unsqueeze(0)
        return self.head(F.gelu(buf[-1]))


class AutopoieticMetabolismNet(nn.Module):
    def __init__(self, in_dim, out_dim, width=44, depth=4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.micro_blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(width, 4), nn.GELU(), nn.Linear(4, width))
            for _ in range(depth - 1)
        ])
        for b in self.micro_blocks:
            nn.init.zeros_(b[-1].weight)
        self.gate_logits = nn.Parameter(torch.zeros(depth - 1, width))
        self.head = nn.Linear(width, out_dim)

    def forward(self, x):
        h = F.gelu(self.in_proj(x))
        for i, (layer, blk) in enumerate(zip(self.layers, self.micro_blocks)):
            g = torch.sigmoid(self.gate_logits[i]).unsqueeze(0)
            h = F.gelu(layer(h) + blk(h)) * g
        return self.head(h)


class PerimeterTopologyNet(nn.Module):
    def __init__(self, in_dim, out_dim, width=44, depth=4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.anchor_u = nn.Parameter(torch.rand(1, width))
        self.head = nn.Linear(width, out_dim)

    def _tri_point(self, u):
        u = u % 1.0
        s = u * 3.0
        x = torch.where(s < 1.0, s, torch.where(s < 2.0, 1.0 - 0.5 * (s - 1.0), 0.5 - 0.5 * (s - 2.0)))
        y = torch.where(s < 1.0, torch.zeros_like(s), torch.where(s < 2.0, 0.866 * (s - 1.0), 0.866 * (1.0 - (s - 2.0))))
        return x, y

    def forward(self, x):
        h = F.gelu(self.in_proj(x))
        ax, ay = self._tri_point(self.anchor_u)
        for layer in self.layers:
            z = layer(h)
            px, py = self._tri_point(torch.sigmoid(z))
            chord = torch.sqrt((px - ax) ** 2 + (py - ay) ** 2 + 1e-6)
            h = F.gelu(z) * (0.5 + chord)
        return self.head(h)


class MultiScaleScannerNet(nn.Module):
    def __init__(self, in_dim, out_dim, width=44, depth=4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.micro_scan = nn.Sequential(nn.Linear(1, 4), nn.GELU(), nn.Linear(4, 1))
        self.fuse = nn.Linear(width + 3, width)
        self.head = nn.Linear(width, out_dim)

    def forward(self, x):
        h = F.gelu(self.in_proj(x))
        for layer in self.layers:
            h = F.gelu(layer(h))
        scan_feat = self.micro_scan(h.unsqueeze(-1)).squeeze(-1)
        g_mean = h.mean(dim=1, keepdim=True)
        g_std = h.std(dim=1, keepdim=True) + 1e-5
        g_max = h.max(dim=1, keepdim=True).values
        fused = F.gelu(self.fuse(torch.cat([h + 0.3 * scan_feat, g_mean, g_std, g_max], dim=1)))
        return self.head(fused)


class HybridTailNet(nn.Module):
    def __init__(self, in_dim, out_dim, width=44, depth=4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, width)
        self.layers = nn.ModuleList([nn.Linear(width, width) for _ in range(depth - 1)])
        self.non_neuron = nn.Sequential(nn.Linear(3, 6), nn.GELU(), nn.Linear(6, 2))
        self.head = nn.Linear(width + 2, out_dim)

    def forward(self, x):
        h = F.gelu(self.in_proj(x))
        energy = torch.zeros(x.size(0), 1, device=x.device)
        for layer in self.layers:
            h = F.gelu(layer(h))
            energy = energy + h.abs().mean(dim=1, keepdim=True)
        tail_in = torch.cat([energy, h.std(dim=1, keepdim=True), h.max(dim=1, keepdim=True).values], dim=1)
        tail = self.non_neuron(tail_in)
        return self.head(torch.cat([h, tail], dim=1))


class CellAndEdgeNeuronNet(nn.Module):
    def __init__(self, in_dim, out_dim, n_cells_1=5, n_cells_2=4, cell_hidden=4):
        super().__init__()
        self.c1 = n_cells_1
        self.c2 = n_cells_2
        k_in = min(3, in_dim)
        combos = list(itertools.combinations(range(in_dim), k_in))
        np.random.RandomState(42).shuffle(combos)
        self.v_dim = 5
        while len(combos) < n_cells_1 * self.v_dim:
            combos.extend(combos if combos else [(0,) * k_in])
        idx1 = [combos[i * self.v_dim : (i + 1) * self.v_dim] for i in range(n_cells_1)]
        self.register_buffer('idx1', torch.tensor(idx1, dtype=torch.long))

        self.cw1 = nn.Parameter(torch.randn(n_cells_1, self.v_dim, k_in, cell_hidden) * 0.4)
        self.cb1 = nn.Parameter(torch.zeros(n_cells_1, self.v_dim, cell_hidden))
        self.cw2 = nn.Parameter(torch.randn(n_cells_1, self.v_dim, cell_hidden) * 0.4)
        self.cb2 = nn.Parameter(torch.zeros(n_cells_1, self.v_dim))

        v_pairs = list(itertools.combinations(range(self.v_dim), 2))
        e_idx = [v_pairs[:n_cells_2] for _ in range(n_cells_1)]
        self.register_buffer('e_idx', torch.tensor(e_idx, dtype=torch.long))
        self.ew = nn.Parameter(torch.randn(n_cells_1, n_cells_2, 2) * 0.45)
        self.eb = nn.Parameter(torch.zeros(n_cells_1, n_cells_2))

        self.mid = nn.Linear(n_cells_1 * n_cells_2, 24)
        self.head = nn.Linear(24, out_dim)

    def forward(self, x):
        B = x.size(0)
        xg = x[:, self.idx1]
        hc = F.gelu(torch.einsum('bcvk,cvkh->bcvh', xg, self.cw1) + self.cb1)
        v = F.gelu(torch.einsum('bcvh,cvh->bcv', hc, self.cw2) + self.cb2)
        idx_e = self.e_idx.unsqueeze(0).expand(B, -1, -1, -1)
        v_e = v.unsqueeze(2).expand(-1, -1, self.c2, -1)
        ein = torch.gather(v_e, 3, idx_e)
        eout = F.gelu(torch.einsum('biok,iok->bio', ein, self.ew) + self.eb).reshape(B, -1)
        return self.head(F.gelu(self.mid(eout)))


def build_all_11_models(in_dim, out_dim, base_width=40):
    ref = StandardMLP(in_dim, out_dim, width=base_width, depth=4)
    target = count_params(ref)

    models = {
        '01. Standard MLP (Baseline)': ref,
        '02. ResNet-MLP (Skip Baseline)': match_width(lambda w: ResNetMLP(in_dim, out_dim, w, 4), target, step=2),
        '03. Selective8Subgroup (NO Act)': match_width(lambda w: Selective8SubgroupNet(in_dim, out_dim, w, 4, False), target, step=8, min_w=16),
        '04. Selective8Subgroup (+ GELU)': match_width(lambda w: Selective8SubgroupNet(in_dim, out_dim, w, 4, True), target, step=8, min_w=16),
        '05. ElasticConservationNet': match_width(lambda w: ElasticConservationNet(in_dim, out_dim, w, 4), target, step=2),
        '06. SuperfluidHeliumNet': match_width(lambda w: SuperfluidHeliumNet(in_dim, out_dim, w, 4), target, step=2),
        '07. AutopoieticMetabolismNet': match_width(lambda w: AutopoieticMetabolismNet(in_dim, out_dim, w, 4), target, step=2),
        '08. PerimeterTopologyNet': match_width(lambda w: PerimeterTopologyNet(in_dim, out_dim, w, 4), target, step=2),
        '09. MultiScaleScannerNet': match_width(lambda w: MultiScaleScannerNet(in_dim, out_dim, w, 4), target, step=2),
        '10. HybridTailNet': match_width(lambda w: HybridTailNet(in_dim, out_dim, w, 4), target, step=2),
        '11. CellAndEdgeNeuronNet': CellAndEdgeNeuronNet(in_dim, out_dim, n_cells_1=6, n_cells_2=5, cell_hidden=5),
    }
    return models


print('All 11 architectures registered successfully!')
