import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.block(x))

class ResMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_blocks, out_dim):
        super().__init__()
        self.init_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU()
        )
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim) for _ in range(num_blocks)
        ])
        self.final_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = self.init_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.final_proj(x)

def build_mlp(in_dim, hidden_dim, fc_num_layers, out_dim):
    return ResMLP(in_dim, hidden_dim, fc_num_layers, out_dim)