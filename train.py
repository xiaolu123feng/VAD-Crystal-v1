import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import radius_graph
from torch_scatter import scatter
import numpy as np
from tqdm import tqdm
import os
import sys
import logging
import warnings
from math import sqrt
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# 导入外部模块
from encoder import DimeNetPlusPlusWrap
from model_MLP import build_mlp
from decoder import AdvancedGNNDecoder
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True

# ================= 0. 日志配置 =================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(message)s',
    handlers=[
        logging.FileHandler("vae_training_3d_spread.log", mode='w'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# ================= 损失函数库 =================

def wrapped_smooth_l1_loss(pred, target):
    diff = pred - target; diff = diff - torch.round(diff); return F.smooth_l1_loss(diff, torch.zeros_like(diff))

def wrapped_pbc_l1_loss(pred, target):
    diff = pred - target; diff = diff - torch.round(diff); return torch.mean(torch.abs(diff))

def local_density_loss(frac_coords, lat_matrix, batch, sigma=0.8, density_threshold=1.5):
    diff_frac = frac_coords.unsqueeze(1) - frac_coords.unsqueeze(0)
    diff_frac = diff_frac - torch.round(diff_frac)
    batch_mask = batch.unsqueeze(1) == batch.unsqueeze(0)
    eye_mask = torch.eye(batch.size(0), dtype=torch.bool, device=batch.device)
    valid_mask = batch_mask & (~eye_mask)
    row, col = torch.where(valid_mask)
    if row.numel() == 0:
        return torch.tensor(0.0, device=frac_coords.device)
    diff_frac_valid = diff_frac[row, col]
    lat_valid = lat_matrix[batch[row]]
    diff_cart = torch.einsum('ei,eij->ej', diff_frac_valid, lat_valid)
    distances_sq = torch.sum(diff_cart**2, dim=-1)
    density_contributions = torch.exp(-distances_sq / (2 * sigma**2))
    local_density = scatter(density_contributions, row, dim=0, dim_size=frac_coords.size(0), reduce='sum')
    violation = F.relu(local_density - density_threshold)
    return torch.mean(violation**2)

# 🚨 多正样本对比损失
def multi_positive_infonce_loss(features, temperature=0.1, num_views=4):
    features = F.normalize(features, dim=1)
    similarity_matrix = torch.matmul(features, features.T) / temperature
    batch_size = features.size(0) // num_views
    labels = torch.arange(batch_size).repeat(num_views).to(features.device)
    mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()
    mask.fill_diagonal_(0)
    log_prob = similarity_matrix - torch.log(torch.exp(similarity_matrix).sum(1, keepdim=True))
    mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-8)
    loss = -mean_log_prob_pos[mean_log_prob_pos != 0].mean()
    return loss if not torch.isnan(loss) else torch.tensor(0.0).to(features.device)

def boundary_penalty_loss(pred_frac_coords, margin=0.1):
    lower_violation = F.relu(-pred_frac_coords - margin)
    upper_violation = F.relu(pred_frac_coords - 1.0 - margin)
    return torch.mean(lower_violation**2 + upper_violation**2)

def volume_spread_loss(frac_coords, batch, min_variance=0.005):
    """3D 体积扩张损失，防止原子坍缩成平面"""
    loss = 0.0
    num_graphs = batch.max().item() + 1
    for i in range(num_graphs):
        coords_i = frac_coords[batch == i]
        if coords_i.size(0) > 2: 
            var_xyz = torch.var(coords_i, dim=0)
            violation = F.relu(min_variance - var_xyz)
            loss += torch.mean(violation)
    return loss / num_graphs if num_graphs > 0 else 0.0


# ================= 1. 核心控制配置 =================

CONFIG = {
    "MODEL_MODE": "XL",
    "data_path": r"D:\MS\Topic\Speed\code\VAE_modules\test\datasets\mp20_train.pt",
    "batch_size": 32,          # 🚨 4视图下，batch_size减半以防显存溢出
    "lr": 1e-4,
    "epochs": 500,
    "latent_dim": 256,
    "hidden_dim": 512,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "grad_clip": 1.0,
    "kl_target": 0.0005,
    "annealing_epochs": 60,
    "warmup_epochs": 5,
    "TRAIN_PHASE": 2,          # 🚨 直接从二阶段开始即可
    "PHASE2_DECODER": "GNN",
    "PHASE1_WEIGHTS": "XL_phase1_best.pth", # 🚨 请确保一阶段权重文件名正确
    "contrastive_weight": 0.1,
    "temperature": 0.1,
    "noise_level": 0.05,
    "num_views": 4,            # 🚨 开启 4 视图
}

# ================= 2. 数据集定义 =================

class CrystalGraphDataset(torch.utils.data.Dataset):
    def __init__(self, pt_path=None, noise_level=0.05, mode="AXL", num_views=4):
        if pt_path is not None:
            logger.info(f"Loading data from {pt_path}...")
            self.raw_data = torch.load(pt_path, map_location='cpu')
        else:
            self.raw_data =[]
        self.alpha = 1.0 - noise_level; self.sqrt_alpha = sqrt(self.alpha)
        self.sqrt_one_minus_alpha = sqrt(1.0 - self.alpha)
        self.mode = mode
        self.num_views = num_views
        logger.info(f"Dataset initialized: Mode={self.mode}, Noise={noise_level:.3f}, Views={num_views}")

    def __len__(self): return len(self.raw_data)
    def _to_tensor_safe(self, x):
        if isinstance(x, torch.Tensor): return x.clone().detach()
        return torch.tensor(x)

    def __getitem__(self, idx):
        item = self.raw_data[idx]; node_data = item.get('clean', item.get('noisy', item))
        lat_matrix = self._to_tensor_safe(node_data['lat']).reshape(3, 3).float()
        clean_pos = self._to_tensor_safe(node_data['pos']).reshape(-1, 3).float()
        atom_types = self._to_tensor_safe(node_data['spec']).reshape(-1).long()
        
        if self.mode == "XL": atom_types = torch.zeros_like(atom_types)

        target_6dof = self.matrix_to_6dof(lat_matrix)
        lengths, angles = self.matrix_to_params(lat_matrix)

        # 🚨 动态生成 4 个加噪视图
        views =[]
        for _ in range(self.num_views):
            noise = torch.randn_like(clean_pos)
            noisy_pos = (self.sqrt_alpha * clean_pos + self.sqrt_one_minus_alpha * noise) % 1.0
            data = Data(frac_coords=noisy_pos, atom_types=atom_types, x=atom_types, 
                        lengths=lengths.unsqueeze(0), angles=angles.unsqueeze(0), 
                        num_atoms=torch.tensor([len(atom_types)]), num_nodes=len(atom_types), 
                        y_lat=lat_matrix.unsqueeze(0), y_pos=clean_pos, 
                        y_spec=atom_types, y_lat_6dof=target_6dof.unsqueeze(0))
            views.append(data)
        return tuple(views)

    def matrix_to_params(self, matrix):
        is_batch = (matrix.dim() == 3);
        if not is_batch: matrix = matrix.unsqueeze(0)
        lengths = torch.sqrt(torch.sum(matrix ** 2, dim=-1) + 1e-8)
        v_a, v_b, v_c = matrix[:, 0, :], matrix[:, 1, :], matrix[:, 2, :]
        def get_angle(v1, v2, l1, l2):
            cosine = torch.clamp(torch.sum(v1 * v2, dim=-1) / (l1 * l2 + 1e-8), -0.999, 0.999);
            return torch.acos(cosine) * 180.0 / np.pi
        alpha, beta, gamma = get_angle(v_b, v_c, lengths[:, 1], lengths[:, 2]), get_angle(v_a, v_c, lengths[:, 0], lengths[:, 2]), get_angle(v_a, v_b, lengths[:, 0], lengths[:, 1])
        angles = torch.stack([alpha, beta, gamma], dim=-1)
        if not is_batch: return lengths.squeeze(0), angles.squeeze(0)
        return lengths, angles

    def matrix_to_6dof(self, matrix):
        is_batch = (matrix.dim() == 3);
        if not is_batch: matrix = matrix.unsqueeze(0)
        lengths = torch.sqrt(torch.sum(matrix ** 2, dim=-1) + 1e-8)
        v_a, v_b, v_c = matrix[:, 0, :], matrix[:, 1, :], matrix[:, 2, :]
        cosine_gamma = torch.clamp(torch.sum(v_a * v_b, dim=-1) / (lengths[:, 0] * lengths[:, 1] + 1e-8), -0.999, 0.999)
        cosine_beta = torch.clamp(torch.sum(v_a * v_c, dim=-1) / (lengths[:, 0] * lengths[:, 2] + 1e-8), -0.999, 0.999)
        cosine_alpha = torch.clamp(torch.sum(v_b * v_c, dim=-1) / (lengths[:, 1] * lengths[:, 2] + 1e-8), -0.999, 0.999)
        sine_gamma = torch.sqrt(1.0 - cosine_gamma ** 2 + 1e-8);
        Y11 = lengths[:, 0]; Y21 = lengths[:, 1] * cosine_gamma; Y22 = lengths[:, 1] * sine_gamma
        Y31 = lengths[:, 2] * cosine_beta; Y32 = lengths[:, 2] * (cosine_alpha - cosine_beta * cosine_gamma) / sine_gamma
        Y33_sq = lengths[:, 2] ** 2 - Y31 ** 2 - Y32 ** 2; Y33 = torch.sqrt(torch.clamp(Y33_sq, min=1e-5))
        log_diag = torch.log(torch.stack([Y11, Y22, Y33], dim=1) + 1e-8);
        off_diag = torch.stack([Y21, Y31, Y32], dim=1); res = torch.cat([log_diag, off_diag], dim=1)
        if not is_batch: return res.squeeze(0)
        return res

# ================= 3. VAE 模型 =================

class MLPPoolingDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__(); self.net = build_mlp(in_dim, hidden_dim, 4, 3)
    def forward(self, dec_input, lat_matrix, batch): return self.net(dec_input) 

class CrystalVAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.latent_dim, self.hidden_dim = config['latent_dim'], config['hidden_dim']
        self.mode = config.get("MODEL_MODE", "AXL")
        self.encoder = DimeNetPlusPlusWrap(num_targets=self.hidden_dim, hidden_channels=self.hidden_dim // 2, out_emb_channels=self.hidden_dim, num_blocks=5, cutoff=7.0, otf_graph=True)
        self.feat_norm = nn.LayerNorm(self.hidden_dim)
        self.fc_mu = nn.Linear(self.hidden_dim, self.latent_dim); self.fc_var = nn.Linear(self.hidden_dim, self.latent_dim)
        self.lat_decoder = build_mlp(self.latent_dim, self.hidden_dim, 3, 6)
        if self.mode == "XL":
            logger.info("-> Model Layer: XL Mode (Species agnostic)"); self.type_decoder = None; self.type_emb = nn.Embedding(1, 128)
        else:
            logger.info("-> Model Layer: AXL Mode (Predicting species)"); self.type_decoder = build_mlp(self.latent_dim, self.hidden_dim, 3, 101); self.type_emb = nn.Embedding(101, 128)
        self.idx_emb = nn.Embedding(20, 32)
        dec_in_dim = self.latent_dim + 128 + 32
        if config['TRAIN_PHASE'] == 1: self.pos_decoder = MLPPoolingDecoder(dec_in_dim, self.hidden_dim)
        elif config['PHASE2_DECODER'] == "GNN": self.pos_decoder = AdvancedGNNDecoder(dec_in_dim, self.hidden_dim)
        else: raise ValueError("🚨 TRAIN_PHASE 必须为 1 或 2")
        self._initialize_for_stability()

    def _initialize_for_stability(self):
        nn.init.normal_(self.fc_mu.weight, mean=0.0, std=0.01); nn.init.zeros_(self.fc_mu.bias)
        nn.init.normal_(self.fc_var.weight, mean=0.0, std=0.01); nn.init.constant_(self.fc_var.bias, -5.0)

    def reparameterize(self, mu, logvar):
        logvar = torch.clamp(logvar, min=-10.0, max=5.0); std = torch.exp(0.5 * logvar); return mu + torch.randn_like(std) * std

    def encode(self, data):
        graph_feats, _ = self.encoder(data); graph_feats = self.feat_norm(graph_feats); mu, logvar = self.fc_mu(graph_feats), self.fc_var(graph_feats); logvar = torch.clamp(logvar, min=-10, max=5); return mu, logvar

    def decode(self, z, data, epoch):
        z_expanded = z[data.batch]; pred_lat_params = self.lat_decoder(z)
        if self.mode == "XL":
            pred_type_logits = None; type_feat = self.type_emb(torch.zeros_like(data.x))
        else:
            pred_type_logits = self.type_decoder(z_expanded); type_feat = F.softmax(pred_type_logits, dim=-1) @ self.type_emb.weight
        lat_matrix_for_decoder = data.y_lat if epoch < CONFIG.get('warmup_epochs', 5) else self.params_to_matrix(pred_lat_params)
        node_idx = torch.cat([torch.arange(n.item()) for n in data.num_atoms]).to(CONFIG['device']); idx_feat = self.idx_emb(node_idx)
        dec_input = torch.cat([z_expanded, type_feat, idx_feat], dim=-1)
        pred_frac_coords = self.pos_decoder(dec_input, lat_matrix_for_decoder, data.batch)
        return {"pred_lat_params": pred_lat_params, "pred_type_logits": pred_type_logits, "pred_frac_coords": pred_frac_coords}

    def forward(self, data, epoch):
        mu, logvar = self.encode(data); z = self.reparameterize(mu, logvar); return self.decode(z, data, epoch), mu, logvar

    def params_to_matrix(self, params):
        log_diag = torch.clamp(params[:, :3], -5.0, 5.0); diag = torch.exp(log_diag); off_diag = params[:, 3:]
        v1 = torch.stack([diag[:, 0], torch.zeros_like(diag[:, 0]), torch.zeros_like(diag[:, 0])], dim=1)
        v2 = torch.stack([off_diag[:, 0], diag[:, 1], torch.zeros_like(diag[:, 0])], dim=1)
        v3 = torch.stack([off_diag[:, 1], off_diag[:, 2], diag[:, 2]], dim=1)
        return torch.stack([v1, v2, v3], dim=1)

# ================= 4. 双阶段智能训练循环 =================

def train():
    phase = CONFIG['TRAIN_PHASE']
    logger.info(f"=== Starting Training PHASE {phase} on {CONFIG['device']} ===")
    
    dataset = CrystalGraphDataset(CONFIG['data_path'], noise_level=CONFIG['noise_level'], mode=CONFIG['MODEL_MODE'], num_views=CONFIG['num_views'])
    
    def collate_fn(batch_list):
        num_views = len(batch_list[0])
        # 将 4 个视图分别组合成 4 个 Batch
        return [Batch.from_data_list([d[i] for d in batch_list]) for i in range(num_views)]
        
    loader = DataLoader(dataset, batch_size=CONFIG['batch_size'], shuffle=True, collate_fn=collate_fn)
    model = CrystalVAE(CONFIG).to(CONFIG['device'])
    
    if phase == 2:
        weight_path = CONFIG['PHASE1_WEIGHTS']
        if not os.path.exists(weight_path): raise FileNotFoundError(f"Phase 2 needs Phase 1 weights! Cannot find: {weight_path}")
        logger.info(f"Loading Phase 1 weights from {weight_path}...")
        phase1_state = torch.load(weight_path, map_location=CONFIG['device'])
        model.load_state_dict(phase1_state, strict=False)
        logger.info("Freezing Encoder and Base MLPs to align complex geometry...")
        trainable_layers =[]
        for name, param in model.named_parameters():
            if 'pos_decoder' in name: param.requires_grad = True; trainable_layers.append(name)
            else: param.requires_grad = False
        trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    else:
        trainable_params = model.parameters()
        
    optimizer = torch.optim.AdamW(trainable_params, lr=CONFIG['lr'], weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    best_recon = float('inf')
    is_tty = os.isatty(sys.stdout.fileno())

    history = {key: [] for key in['total', 'pos', 'lat', 'clash', 'bound', 'kl', 'infonce', 'spread']}

    for epoch in range(CONFIG['epochs']):
        model.train()
        
        epoch_losses = {key: 0.0 for key in history.keys()}
        kl_coeff = (CONFIG['kl_target'] * min(1.0, epoch / CONFIG.get('annealing_epochs', 60))) if phase == 1 else 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{CONFIG['epochs']}", disable=not is_tty)
        
        for batch_idx, views in enumerate(pbar):
            # 将所有视图放入显存
            views = [v.to(CONFIG['device']) for v in views]
            optimizer.zero_grad()
            
            if phase == 1:
                # 🚨 一阶段：交叉重构与多视图对比学习
                # 1. 拼接所有视图提取 mu
                all_views_list = [item for view in views for item in view.to_data_list()]
                combined_batch = Batch.from_data_list(all_views_list).to(CONFIG['device'])
                mu, logvar = model.encode(combined_batch)
                
                # 计算多正样本对比损失
                loss_infonce = multi_positive_infonce_loss(mu, temperature=CONFIG['temperature'], num_views=CONFIG['num_views'])
                loss_kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
                
                # 🚨 交叉重构核心：计算这 4 个噪声版本在潜空间的“几何中心”
                curr_batch_size = len(views[0].to_data_list())
                mu_reshaped = mu.view(CONFIG['num_views'], curr_batch_size, -1)
                mu_avg = mu_reshaped.mean(dim=0) # [batch_size, latent_dim]
                
                # 仅对均值进行重参数化解码
                z_avg = model.reparameterize(mu_avg, torch.zeros_like(mu_avg))
                
                # 解码一次
                avg_decode_batch = views[0].clone() # 借用第一个视图的图结构信息
                out = model.decode(z_avg, avg_decode_batch, epoch)
                
                # 🚨 交叉重构：让解码结果逼近所有 4 个不同的噪声分布！
                loss_pos = 0.0
                for v_batch in views:
                    # 注意：我们要逼近的是输入时的加噪坐标 frac_coords
                    loss_pos += wrapped_smooth_l1_loss(out['pred_frac_coords'], v_batch.frac_coords) * 200.0
                loss_pos /= CONFIG['num_views']
                
                loss_lat = F.smooth_l1_loss(out['pred_lat_params'], views[0].y_lat_6dof) * 50.0
                loss_type = torch.tensor(0.0).to(CONFIG['device']) if model.mode == "XL" else F.cross_entropy(out['pred_type_logits'], views[0].y_spec.long()) * 50.0
                loss_bound = boundary_penalty_loss(out['pred_frac_coords']) * 100.0
                
                recon_loss = loss_type + loss_pos + loss_lat + loss_bound
                loss = recon_loss + kl_coeff * loss_kl + CONFIG['contrastive_weight'] * loss_infonce
                loss_clash = torch.tensor(0.0); loss_spread = torch.tensor(0.0)
                
            else: 
                # 🚨 二阶段：仅使用第一个视图（因为 Decoder 只是做物理精修）
                batch1 = views[0]
                out, _, _ = model(batch1, epoch)
                
                # 目标是精修回真正的干净晶格
                loss_pos = wrapped_pbc_l1_loss(out['pred_frac_coords'], batch1.y_pos) * 200.0
                loss_lat = F.l1_loss(out['pred_lat_params'], batch1.y_lat_6dof) * 50.0
                loss_type = torch.tensor(0.0).to(CONFIG['device']) if model.mode == "XL" else F.cross_entropy(out['pred_type_logits'], batch1.y_spec.long()) * 50.0
                
                # 二阶段专属：打破 2D 诅咒的物理惩罚
                density_weight = 100.0 if epoch >= 5 else 20.0
                loss_clash = local_density_loss(out['pred_frac_coords'], batch1.y_lat, batch1.batch, sigma=0.8, density_threshold=1.2) * density_weight
                loss_bound = boundary_penalty_loss(out['pred_frac_coords']) * 200.0
                loss_spread = volume_spread_loss(out['pred_frac_coords'], batch1.batch) * 50.0
                
                recon_loss = loss_type + loss_pos + loss_lat + loss_clash + loss_bound + loss_spread
                loss_kl, loss_infonce = torch.tensor(0.0), torch.tensor(0.0)
                loss = recon_loss
            
            if torch.isnan(loss): 
                logger.warning(f"Warning: NaN/Inf loss detected. Skipping batch.")
                continue
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), CONFIG['grad_clip'])
            optimizer.step()
            
            # 统一记录
            epoch_losses['total'] += loss.item(); epoch_losses['pos'] += loss_pos.item(); epoch_losses['lat'] += loss_lat.item()
            epoch_losses['clash'] += loss_clash.item(); epoch_losses['bound'] += loss_bound.item()
            epoch_losses['kl'] += loss_kl.item() if phase == 1 else 0.0
            epoch_losses['infonce'] += loss_infonce.item() if phase == 1 else 0.0
            epoch_losses['spread'] += loss_spread.item()
            
            if is_tty: 
                if phase == 1:
                    pbar.set_postfix({"Recon": f"{loss_pos.item():.2f}", "InfoNCE": f"{loss_infonce.item():.2f}"})
                else:
                    pbar.set_postfix({"Pos": f"{loss_pos.item():.2f}", "Density": f"{loss_clash.item():.2f}", "Spread": f"{loss_spread.item():.2f}"})
            
        safe_len = max(1, len(loader))
        for key in epoch_losses:
            history[key].append(epoch_losses[key] / safe_len)
        
        avg_pos = history['pos'][-1]
        scheduler.step(avg_pos) 
        
        logger.info(f"=== Ep {epoch+1:03d} === | Pos: {avg_pos:.2f} | Lat: {history['lat'][-1]:.2f} | "
                    f"Density: {history['clash'][-1]:.2f} | Spread: {history['spread'][-1]:.2f} | "
                    f"Bound: {history['bound'][-1]:.2f} | InfoNCE: {history['infonce'][-1]:.2f}")
        
        if avg_pos < best_recon and avg_pos > 0 and epoch >= 5:
            best_recon = avg_pos
            mode_prefix = "XL_" if CONFIG["MODEL_MODE"] == "XL" else "AXL_"
            save_name = f"{mode_prefix}phase{phase}_best.pth"
            torch.save(model.state_dict(), save_name)
            logger.info(f"  -->[Saved Best Model] {save_name} (Best Pos: {best_recon:.4f})")

    mode_prefix = "XL_" if CONFIG["MODEL_MODE"] == "XL" else "AXL_"
    final_save_name = f"{mode_prefix}phase{phase}_last.pth"
    torch.save(model.state_dict(), final_save_name)
    logger.info(f"Training Complete! Final weights saved as {final_save_name}")

    logger.info("Generating training loss curves...")
    plot_training_curves(history, phase, CONFIG["MODEL_MODE"], CONFIG['PHASE2_DECODER'])

def plot_training_curves(history, phase, mode, decoder_name):
    epochs = range(1, len(history['total']) + 1)
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    plt.plot(epochs, history['total'], label='Total Loss'); plt.plot(epochs, history['pos'], label='Pos Loss (Active)', linewidth=2)
    plt.title('Overall & Position Reconstruction'); plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.subplot(2, 2, 2)
    plt.plot(epochs, history['lat'], label='Lat Loss (Frozen/Active)', color='orange')
    plt.title('Lattice Reconstruction (Baseline)'); plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.subplot(2, 2, 3)
    plt.plot(epochs, history['clash'], label='Density Loss', color='red')
    plt.plot(epochs, history['bound'], label='Boundary Loss', color='purple')
    plt.plot(epochs, history['spread'], label='Spread Loss', color='cyan') 
    plt.title('Physical Constraints'); plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.subplot(2, 2, 4)
    if phase == 1:
        plt.plot(epochs, history['kl'], label='KL Divergence', color='green')
        plt.plot(epochs, history['infonce'], label='InfoNCE Loss', color='brown')
        plt.title('Latent Space Constraints'); plt.legend()
    else:
        plt.text(0.5, 0.5, 'N/A in Phase 2', ha='center', va='center', fontsize=15)
        plt.title('Latent Space Constraints (Frozen)')
    plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    mode_prefix = "XL_" if mode == "XL" else "AXL_"
    filename = f"training_curves_{mode_prefix}phase{phase}.png"
    plt.savefig(filename, dpi=300)
    logger.info(f"Training curves saved as '{filename}'")
    plt.close()

if __name__ == "__main__":
    try:
        train()
    except Exception as e:
        logger.error(f"Error during training: {e}", exc_info=True)