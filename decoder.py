import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import radius_graph
from torch_scatter import scatter
import numpy as np

# ================= 辅助函数与基础模块 =================

def build_mlp(in_dim, hidden_dim, fc_num_layers, out_dim):
    """构建多层感知机 (MLP)"""
    layers =[nn.Linear(in_dim, hidden_dim), nn.SiLU()]
    for _ in range(fc_num_layers - 2):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)

def get_pbc_distances(frac_coords, edge_index, lat_matrix, batch):
    """计算带有周期性边界条件 (PBC) 的相对笛卡尔向量和距离"""
    row, col = edge_index
    diff_frac = frac_coords[row] - frac_coords[col]
    diff_frac = diff_frac - torch.round(diff_frac)
    edge_lat = lat_matrix[batch[row]]
    diff_cart = torch.einsum('ei,eij->ej', diff_frac, edge_lat)
    distances = torch.sqrt(torch.sum(diff_cart**2, dim=-1) + 1e-8)
    return distances, diff_cart

# 🚨 新增：获取三体 (Triplet) 索引与几何特征
def get_triplets(edge_index, diff_cart):
    """
    找出所有以 i 为中心的三体关系 j -> i <- k。
    计算它们的夹角余弦值，以及用于垂直受力的叉乘法向量。
    """
    row, col = edge_index
    E = row.size(0)
    
    # 找到所有具有相同目标节点 i (即 row 相同) 的边对
    same_target = row.unsqueeze(1) == row.unsqueeze(0)
    # 排除自己和自己的边
    not_self = torch.eye(E, dtype=torch.bool, device=row.device).logical_not()
    valid_pairs = same_target & not_self
    
    e1, e2 = torch.where(valid_pairs)
    
    # 中心原子 i 的索引
    i_nodes = row[e1]
    
    # 向量 v_ij 和 v_ik (均从中心原子 i 指向外侧邻居)
    # 注意：diff_cart 是 x_i - x_j，所以指向 j 的向量是 -diff_cart
    v_ij = -diff_cart[e1]
    v_ik = -diff_cart[e2]
    
    # 1. 计算夹角余弦值
    cos_theta = F.cosine_similarity(v_ij, v_ik, dim=-1, eps=1e-8)
    
    # 2. 计算法向量 (叉乘)，这是打破平面坍缩的终极几何力量！
    cross_vec = torch.cross(v_ij, v_ik, dim=-1)
    
    return e1, e2, i_nodes, cos_theta, cross_vec


class RBFExpansion(nn.Module):
    """距离的径向基函数 (RBF) 扩展"""
    def __init__(self, d_min=0.0, d_max=8.0, num_bins=50):
        super().__init__()
        self.filter = nn.Parameter(torch.linspace(d_min, d_max, num_bins), requires_grad=False)
        self.var = (d_max - d_min) / num_bins
    def forward(self, d):
        return torch.exp(-((d.unsqueeze(-1) - self.filter)**2) / self.var**2)

# 🚨 新增：角度的 RBF 扩展
class AngleExpansion(nn.Module):
    """角度余弦值的径向基函数扩展"""
    def __init__(self, num_bins=20):
        super().__init__()
        # 余弦值域为 [-1, 1]
        self.filter = nn.Parameter(torch.linspace(-1.0, 1.0, num_bins), requires_grad=False)
        self.var = 2.0 / num_bins
    def forward(self, cos_theta):
        return torch.exp(-((cos_theta.unsqueeze(-1) - self.filter)**2) / self.var**2)

# ================= 核心 3-Body GNN 解码器 =================

class AdvancedGNNDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers=4, cutoff=7.0):
        super().__init__()
        self.cutoff = cutoff
        self.num_layers = num_layers
        
        # 初始特征映射
        self.net = build_mlp(in_dim, hidden_dim, 4, hidden_dim) 
        self.output_proj = nn.Linear(hidden_dim, 3) 
        self.node_proj = nn.Linear(in_dim, hidden_dim)
        
        self.rbf = RBFExpansion(0.0, cutoff, 50)
        self.angle_rbf = AngleExpansion(num_bins=20) # 20 维的角度特征
        
        # 🚨 1. Edge 消息网络 (二体交互)
        self.edge_net = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim * 2 + 50, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            for _ in range(num_layers)
        ])
        
        # 🚨 2. Triplet 消息网络 (三体角度交互)
        self.triplet_net = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim * 2 + 20, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            for _ in range(num_layers)
        ])
        
        # 🚨 3. Node 更新网络
        self.node_net = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
            for _ in range(num_layers)
        ])
        
        # 🚨 4. 平面受力预测 (沿着 v_ij 方向)
        self.coord_update_net = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1, bias=False))
            for _ in range(num_layers)
        ])
        
        # 🚨 5. 垂直法向受力预测 (沿着 v_ij x v_ik 叉乘方向)
        self.cross_update_net = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1, bias=False))
            for _ in range(num_layers)
        ])

    def forward(self, z_node, lat_matrix, batch):
        h_init = self.net(z_node)
        frac_coords = self.output_proj(h_init)

        # 3D 对称性破缺，确保叉乘向量不为0
        if self.training:
            frac_coords = frac_coords + torch.randn_like(frac_coords) * 0.05
        
        h = self.node_proj(z_node)

        # 迭代更新
        for layer_idx in range(self.num_layers):
            with torch.no_grad():
                curr_cart = torch.einsum('ni,nij->nj', frac_coords, lat_matrix[batch])
                edge_index = radius_graph(curr_cart, r=self.cutoff, batch=batch, max_num_neighbors=20)
            
            row, col = edge_index
            E = row.size(0)
            if E == 0: continue
                
            # === 二体 (2-Body) 信息 ===
            distances, diff_cart = get_pbc_distances(frac_coords, edge_index, lat_matrix, batch)
            edge_attr = self.rbf(distances)
            edge_input = torch.cat([h[row], h[col], edge_attr], dim=-1)
            e_ij = self.edge_net[layer_idx](edge_input) # 边特征
            
            # === 三体 (3-Body) 信息 ===
            # 提取 j -> i <- k 关系
            e1, e2, i_nodes, cos_theta, cross_vec = get_triplets(edge_index, diff_cart)
            
            if e1.numel() > 0:
                angle_attr = self.angle_rbf(cos_theta)
                triplet_input = torch.cat([e_ij[e1], e_ij[e2], angle_attr], dim=-1)
                m_triplet = self.triplet_net[layer_idx](triplet_input) # 三体消息
                
                # 将三体消息聚合回边上
                e_ij_updated = e_ij + scatter(m_triplet, e1, dim=0, dim_size=E, reduce='mean')
                
                # 计算垂直于平面的 3D 推拉力 (叉乘受力)
                cross_weight = self.cross_update_net[layer_idx](m_triplet)
                delta_cart_3body = scatter(cross_vec * cross_weight, i_nodes, dim=0, dim_size=h.size(0), reduce='mean')
            else:
                e_ij_updated = e_ij
                delta_cart_3body = 0.0
            
            # === 节点特征更新 ===
            aggr_edge = scatter(e_ij_updated, row, dim=0, dim_size=h.size(0), reduce='mean')
            node_input = torch.cat([h, aggr_edge], dim=-1)
            h = h + self.node_net[layer_idx](node_input)
            
            # === 坐标等变更新 ===
            # 平面受力 (沿着原子连线方向)
            weight_2body = self.coord_update_net[layer_idx](e_ij_updated)
            delta_cart_2body = scatter(diff_cart * weight_2body, row, dim=0, dim_size=h.size(0), reduce='mean')
            
            # 总笛卡尔偏移 = 二体线性推拉力 + 三体垂直扭矩力
            delta_cart_total = delta_cart_2body + delta_cart_3body
            
            # 映射回分数坐标系更新
            inv_lat = torch.linalg.pinv(lat_matrix[batch])
            delta_frac = torch.einsum('ni,nij->nj', delta_cart_total, inv_lat)
            
            frac_coords = frac_coords + delta_frac

        return frac_coords