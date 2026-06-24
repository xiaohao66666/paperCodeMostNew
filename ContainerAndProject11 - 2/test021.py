import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical
import numpy as np
import decimal
from decimal import Decimal
import os
import json
import time
from datetime import datetime
import math

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 导入 DGL 图神经网络库
import dgl
import dgl.nn as dglnn

from Bus import Bus
from ES import ES
from TaskDataLoader import TaskDataLoader
import Util
import setting
from privacyProtect import LocationPrivacyModule


# ==========================================================
# 修复模块：WarmUpStandardizer (带预热与冻结机制的 Z-Score)
# ==========================================================
class WarmUpStandardizer:
    def __init__(self, epsilon=1e-8, clip_limit=5.0, freeze_step=10000):
        self.n = 0
        self.mean = 0.0
        self.S = 0.0
        self.epsilon = epsilon
        self.clip_limit = float(clip_limit)

        self.freeze_step = freeze_step
        self.is_frozen = False
        self._cached_std = 0.0

    def __call__(self, val):
        val = float(val)
        if not self.is_frozen:
            self.n += 1
            if self.n == 1:
                self.mean = val
                self.S = 0.0
                self._cached_std = 0.0
                return 0.0
            else:
                old_mean = self.mean
                self.mean = old_mean + (val - old_mean) / self.n
                self.S = self.S + (val - old_mean) * (val - self.mean)
                self._cached_std = math.sqrt(self.S / (self.n - 1))

            if self.n >= self.freeze_step:
                self.is_frozen = True
                print(f"\n🔒 [归一化器已冻结] 总步数达到 {self.freeze_step} 步。")
                print(f"🔒 最终锁定指标 -> 均值: {self.mean:.2f}, 标准差: {self._cached_std:.2f}\n")

        if self.n > 1:
            norm_val = (val - self.mean) / (self._cached_std + self.epsilon)
        else:
            norm_val = 0.0

        if norm_val > self.clip_limit:
            return self.clip_limit
        elif norm_val < -self.clip_limit:
            return -self.clip_limit

        return norm_val


# ==========================================================
# 🌟 新增：包装一个自动展平的 GATConv，消除多头注意力的维度冲突
# ==========================================================
class FlattenGATConv(nn.Module):
    def __init__(self, in_feats, out_feats, num_heads):
        super().__init__()
        # 🌟 修复：加入 allow_zero_in_degree=True 放行 0 入度节点
        self.gat = dglnn.GATConv(in_feats, out_feats, num_heads=num_heads, allow_zero_in_degree=True)

    def forward(self, g, feats):
        # gat 输出形状为 (N, num_heads, out_feats)
        h = self.gat(g, feats)
        # 强制将其展平为 (N, num_heads * out_feats) 即 (N, 64)，以便与 SAGEConv 完美对齐
        return h.view(h.shape[0], -1)


# ==========================================================
# 0. 核心升级：包含【残差防丢机制】与【双向边】的解耦 HGNN
# ==========================================================
class DecoupledMigrationHGNN(nn.Module):
    def __init__(self, in_feats_dict, hidden_size=64):
        super().__init__()

        self.encoders = nn.ModuleDict({
            ntype: nn.Linear(dim, hidden_size) for ntype, dim in in_feats_dict.items()
        })

        self.conv1 = dglnn.HeteroGraphConv({
            # 🌟 修复：使用 FlattenGATConv 替换原生的 dglnn.GATConv
            'depends_on': FlattenGATConv(hidden_size, hidden_size // 4, num_heads=4),
            'deployed_on': dglnn.SAGEConv(hidden_size, hidden_size, aggregator_type='mean'),
            'hosts': dglnn.SAGEConv(hidden_size, hidden_size, aggregator_type='mean'),
            'current_connects': dglnn.SAGEConv(hidden_size, hidden_size, aggregator_type='mean'),
            'predicted_connects': dglnn.SAGEConv(hidden_size, hidden_size, aggregator_type='mean')
        }, aggregate='mean')

        self.conv2 = dglnn.HeteroGraphConv({
            # 🌟 修复：使用 FlattenGATConv 替换原生的 dglnn.GATConv
            'depends_on': FlattenGATConv(hidden_size, hidden_size // 4, num_heads=4),
            'deployed_on': dglnn.SAGEConv(hidden_size, hidden_size, aggregator_type='mean'),
            'hosts': dglnn.SAGEConv(hidden_size, hidden_size, aggregator_type='mean'),
            'current_connects': dglnn.SAGEConv(hidden_size, hidden_size, aggregator_type='mean'),
            'predicted_connects': dglnn.SAGEConv(hidden_size, hidden_size, aggregator_type='mean')
        }, aggregate='mean')

    def forward(self, bg):
        x_init = {ntype: self.encoders[ntype](bg.nodes[ntype].data['feat']) for ntype in bg.ntypes}
        h1 = self.conv1(bg, x_init)

        # 现在的 h1 里面已经是全尺寸 [N, 64] 的特征了，这里的 view 不会引发任何问题
        h1 = {k: F.leaky_relu(v.view(v.shape[0], -1)) for k, v in h1.items()}

        for ntype in bg.ntypes:
            if ntype in h1:
                h1[ntype] = h1[ntype] + x_init[ntype]
            else:
                h1[ntype] = x_init[ntype]

        h2 = self.conv2(bg, h1)

        out = {}
        for ntype in bg.ntypes:
            if ntype in h2:
                out[ntype] = F.leaky_relu(h2[ntype].view(h2[ntype].shape[0], -1)) + h1[ntype]
            else:
                out[ntype] = h1[ntype]

        return out


# ==========================================================
# 🌟 1. 彻底解耦的 节点级匹配网络 (去除了 num_vehicles 硬编码)
# ==========================================================
class PrivacyNetwork(nn.Module):
    def __init__(self, in_feats_dict, hidden_size=64):
        super().__init__()
        self.hgnn = DecoupledMigrationHGNN(in_feats_dict, hidden_size=hidden_size)

        # 🌟 修复：输出 4 维 (均值x, 均值y, 对数方差x, 对数方差y)
        self.actor_bus = nn.Sequential(
            nn.Linear(hidden_size + 3, 128), nn.LayerNorm(128), nn.Tanh(),
            nn.Linear(128, 4)
        )

        self.global_proj = nn.Sequential(nn.Linear(hidden_size * 2 * 3 + 3, 256), nn.ReLU())
        self.critic = nn.Sequential(
            nn.Linear(256, 128), nn.LeakyReLU(), nn.Linear(128, 1)
        )

    def get_action(self, bg, global_feats):
        node_feats = self.hgnn(bg)
        bus_h = node_feats['bus']  # [N_bus, H] 不再需要 view 强行指定形状

        # 🌟 修复：利用 dgl 广播将全局特征扩展给每一个车节点
        gf_expanded = dgl.broadcast_nodes(bg, global_feats, ntype='bus')
        bus_in = torch.cat([bus_h, gf_expanded], dim=-1)

        out = self.actor_bus(bus_in)
        mean = out[:, :2]
        # 截断标准差防止数值爆炸
        log_std = torch.clamp(out[:, 2:], min=-2.0, max=0.5)
        std = log_std.exp()
        return mean, std

    def get_value(self, bg, global_feats):
        batch_size = bg.batch_size
        node_feats = self.hgnn(bg)

        pooled = []
        for ntype in ['container', 'bus', 'es']:
            if ntype in node_feats:
                with bg.local_scope():
                    bg.nodes[ntype].data['h'] = node_feats[ntype]
                    feat_mean = dgl.mean_nodes(bg, 'h', ntype=ntype)
                    feat_max = dgl.max_nodes(bg, 'h', ntype=ntype)
                    pooled.append(torch.cat([feat_mean, feat_max], dim=-1))
            else:
                pooled.append(torch.zeros(batch_size, 64 * 2, device=bg.device))

        global_rep = torch.cat(pooled, dim=-1)
        critic_in = torch.cat([global_rep, global_feats], dim=-1)
        critic_feat = self.global_proj(critic_in)
        return self.critic(critic_feat)


class MigrationNetwork(nn.Module):
    def __init__(self, in_feats_dict, hidden_size=64):
        super().__init__()
        self.hgnn = DecoupledMigrationHGNN(in_feats_dict, hidden_size=hidden_size)

        self.q_proj = nn.Sequential(
            nn.Linear(hidden_size + 3, 128), nn.LayerNorm(128), nn.LeakyReLU(),
            nn.Linear(128, 64)
        )
        self.k_proj = nn.Sequential(
            nn.Linear(hidden_size + 3, 128), nn.LayerNorm(128), nn.LeakyReLU(),
            nn.Linear(128, 64)
        )

        # 🌟 修复：引入 act_proj 将变长动作映射为固定长度特征
        self.act_proj = nn.Sequential(nn.Linear(2, 16), nn.ReLU())
        critic_in_dim = (hidden_size * 2 * 3) * 2 + 16 + 3

        self.global_proj = nn.Sequential(nn.Linear(critic_in_dim, 256), nn.ReLU())
        self.critic = nn.Sequential(
            nn.Linear(256, 128), nn.LeakyReLU(), nn.Linear(128, 1)
        )

    def get_action(self, bg_fake, global_feats):
        node_feats = self.hgnn(bg_fake)
        c_h = node_feats['container']
        e_h = node_feats['es']

        # 🌟 修复：动态广播全局特征
        gf_c = dgl.broadcast_nodes(bg_fake, global_feats, ntype='container')
        gf_e = dgl.broadcast_nodes(bg_fake, global_feats, ntype='es')

        c_in = torch.cat([c_h, gf_c], dim=-1)
        e_in = torch.cat([e_h, gf_e], dim=-1)

        Q = self.q_proj(c_in)
        K = self.k_proj(e_in)

        # 🌟 修复：用 torch.split 替代有硬编码的 torch.bmm
        Q_list = torch.split(Q, bg_fake.batch_num_nodes('container').tolist())
        K_list = torch.split(K, bg_fake.batch_num_nodes('es').tolist())

        logits_list = [torch.mm(q, k.t()) / (64 ** 0.5) for q, k in zip(Q_list, K_list)]
        return torch.cat(logits_list, dim=0)

    def _pool_graph_features(self, bg, node_feats, batch_size):
        pooled = []
        for ntype in ['container', 'bus', 'es']:
            if ntype in node_feats:
                with bg.local_scope():
                    bg.nodes[ntype].data['h'] = node_feats[ntype]
                    feat_mean = dgl.mean_nodes(bg, 'h', ntype=ntype)
                    feat_max = dgl.max_nodes(bg, 'h', ntype=ntype)
                    pooled.append(torch.cat([feat_mean, feat_max], dim=-1))
            else:
                pooled.append(torch.zeros(batch_size, 64 * 2, device=bg.device))
        return torch.cat(pooled, dim=-1)

    def get_value(self, bg_real, bg_fake, perturb_action, global_feats):
        batch_size = bg_real.batch_size

        node_feats_real = self.hgnn(bg_real)
        pooled_real = self._pool_graph_features(bg_real, node_feats_real, batch_size)

        node_feats_fake = self.hgnn(bg_fake)
        pooled_fake = self._pool_graph_features(bg_fake, node_feats_fake, batch_size)

        # 🌟 修复：把不定长的扰动动作映射到图中并执行 mean_nodes 池化
        act_h = self.act_proj(perturb_action)
        with bg_real.local_scope():
            bg_real.nodes['bus'].data['act'] = act_h
            pooled_act = dgl.mean_nodes(bg_real, 'act', ntype='bus')

        critic_in = torch.cat([pooled_real, pooled_fake, pooled_act, global_feats], dim=-1)
        critic_feat = self.global_proj(critic_in)
        return self.critic(critic_feat)


# ==========================================================
# 🌟 2. 彻底解耦的 MARL_Agent (支持动态 Batch 处理)
# ==========================================================
class MARL_Agent:
    def __init__(self, in_feats_dict, lr=1e-4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.privacy_agent = PrivacyNetwork(in_feats_dict).to(self.device)
        self.migration_agent = MigrationNetwork(in_feats_dict).to(self.device)

        self.optimizer_p = torch.optim.Adam(self.privacy_agent.parameters(), lr=lr)
        self.optimizer_m = torch.optim.Adam(self.migration_agent.parameters(), lr=lr)

        self.gamma = 0.99
        self.clip_ratio = 0.2
        self.memory = []

    def select_actions(self, real_state_obj, env):
        g_real, gf_real = real_state_obj
        g_real = g_real.to(self.device)
        gf_real = gf_real.unsqueeze(0).to(self.device)

        with torch.no_grad():
            p_mean, p_std = self.privacy_agent.get_action(g_real, gf_real)
            p_dist = Normal(p_mean, p_std)
            perturb_action = p_dist.sample()

            # 单步决策时求和即可，因为只有一张图
            p_log_prob = p_dist.log_prob(perturb_action).sum().item()
            val_p = self.privacy_agent.get_value(g_real, gf_real).squeeze()

            # 将扰动动作平铺，因为环境期待的是 1D 数组
            perturb_np = perturb_action.cpu().numpy().flatten()
            fake_state_obj = env.get_graph_state(is_fake=True, perturb_action=perturb_np)
            g_fake, gf_fake = fake_state_obj
            g_fake = g_fake.to(self.device)
            gf_fake = gf_fake.unsqueeze(0).to(self.device)

            m_logits = self.migration_agent.get_action(g_fake, gf_fake)
            m_dist = Categorical(logits=m_logits)
            migrate_action = m_dist.sample()

            m_log_prob = m_dist.log_prob(migrate_action).sum().item()
            val_m = self.migration_agent.get_value(g_real, g_fake, perturb_action, gf_fake).squeeze()

        return {
            'perturb_action': perturb_np,
            'migrate_action': migrate_action.cpu().numpy(),
            'p_log_prob': p_log_prob,
            'm_log_prob': m_log_prob,
            'fake_state_obj': fake_state_obj,
            'val_p': val_p.item(),
            'val_m': val_m.item()
        }

    def store_transition(self, real_state_obj, fake_state_obj, action_dict, reward_p, reward_m, done):
        self.memory.append((
            real_state_obj, fake_state_obj,
            action_dict['perturb_action'], action_dict['p_log_prob'],
            action_dict['migrate_action'], action_dict['m_log_prob'],
            reward_p, reward_m, action_dict['val_p'], action_dict['val_m'], done
        ))

    def _compute_gae(self, rewards, values, dones):
        returns, advantages = [], []
        gae = 0
        for i in reversed(range(len(rewards))):
            next_val = 0 if i == len(rewards) - 1 else values[i + 1]
            non_terminal = 1.0 - float(dones[i])
            delta = rewards[i] + self.gamma * next_val * non_terminal - values[i]
            gae = delta + self.gamma * 0.95 * non_terminal * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[i])

        adv_ts = torch.tensor(advantages, dtype=torch.float32).to(self.device)
        ret_ts = torch.tensor(returns, dtype=torch.float32).to(self.device)
        if adv_ts.std() > 1e-5: adv_ts = (adv_ts - adv_ts.mean()) / (adv_ts.std() + 1e-8)
        return adv_ts, ret_ts

    def update(self, mini_batch_size=64, ppo_epochs=4):
        if not self.memory: return 0, 0, 0, 0

        states_real_g = [m[0][0] for m in self.memory]
        states_real_gf = torch.stack([m[0][1] for m in self.memory]).to(self.device)

        states_fake_g = [m[1][0] for m in self.memory]
        states_fake_gf = torch.stack([m[1][1] for m in self.memory]).to(self.device)

        # 🌟 修复：改用列表和 torch.cat 来处理尺寸可能变动的 Action 数组
        a_p_list = [torch.tensor(m[2], dtype=torch.float32).to(self.device).view(-1, 2) for m in self.memory]
        a_m_list = [torch.tensor(m[4], dtype=torch.long).to(self.device) for m in self.memory]

        old_log_p = torch.tensor([m[3] for m in self.memory], dtype=torch.float32).to(self.device)
        old_log_m = torch.tensor([m[5] for m in self.memory], dtype=torch.float32).to(self.device)

        r_p = [m[6] for m in self.memory]
        r_m = [m[7] for m in self.memory]
        v_p = [m[8] for m in self.memory]
        v_m = [m[9] for m in self.memory]
        dones = [m[10] for m in self.memory]

        v_p_ts = torch.tensor(v_p, dtype=torch.float32).to(self.device)
        v_m_ts = torch.tensor(v_m, dtype=torch.float32).to(self.device)

        adv_p, ret_p = self._compute_gae(r_p, v_p, dones)
        adv_m, ret_m = self._compute_gae(r_m, v_m, dones)

        dataset_size = len(self.memory)
        loss_p_epoch, loss_m_epoch, ent_p_epoch, ent_m_epoch = 0.0, 0.0, 0.0, 0.0
        update_counts = 0

        for _ in range(ppo_epochs):
            indices = np.random.permutation(dataset_size)

            for start_idx in range(0, dataset_size, mini_batch_size):
                batch_indices = indices[start_idx: start_idx + mini_batch_size]
                if len(batch_indices) < 2: continue

                sub_bg_real = dgl.batch([states_real_g[i] for i in batch_indices]).to(self.device)
                sub_bg_fake = dgl.batch([states_fake_g[i] for i in batch_indices]).to(self.device)

                sub_gf_real = states_real_gf[batch_indices]
                sub_gf_fake = states_fake_gf[batch_indices]

                sub_a_p = torch.cat([a_p_list[i] for i in batch_indices], dim=0)
                sub_a_m = torch.cat([a_m_list[i] for i in batch_indices], dim=0)

                sub_old_log_p = old_log_p[batch_indices]
                sub_old_log_m = old_log_m[batch_indices]
                sub_adv_p, sub_ret_p = adv_p[batch_indices], ret_p[batch_indices]
                sub_adv_m, sub_ret_m = adv_m[batch_indices], ret_m[batch_indices]

                sub_old_v_p = v_p_ts[batch_indices]
                sub_old_v_m = v_m_ts[batch_indices]

                # --- 核心更新 1：隐私位置扰动智能体 ---
                mean, std = self.privacy_agent.get_action(sub_bg_real, sub_gf_real)
                dist_p = Normal(mean, std)

                # 🌟 修复：将节点级的 log_prob 回填进图，按图批次求和
                node_log_p = dist_p.log_prob(sub_a_p).sum(dim=-1)
                sub_bg_real.nodes['bus'].data['log_p'] = node_log_p
                new_log_p = dgl.sum_nodes(sub_bg_real, 'log_p', ntype='bus')

                entropy_p = dist_p.entropy().mean()
                val_p_pred = self.privacy_agent.get_value(sub_bg_real, sub_gf_real).squeeze()

                ratio_p = torch.exp(new_log_p - sub_old_log_p)
                surr1_p = ratio_p * sub_adv_p
                surr2_p = torch.clamp(ratio_p, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * sub_adv_p

                val_p_clipped = sub_old_v_p + torch.clamp(val_p_pred - sub_old_v_p, -self.clip_ratio, self.clip_ratio)
                v_loss1_p = F.mse_loss(val_p_pred, sub_ret_p)
                v_loss2_p = F.mse_loss(val_p_clipped, sub_ret_p)
                critic_loss_p = 0.5 * torch.max(v_loss1_p, v_loss2_p)

                loss_p = -torch.min(surr1_p, surr2_p).mean() + critic_loss_p - 0.05 * entropy_p

                self.optimizer_p.zero_grad()
                loss_p.backward()
                torch.nn.utils.clip_grad_norm_(self.privacy_agent.parameters(), 0.5)
                self.optimizer_p.step()

                # --- 核心更新 2：容器迁移调度智能体 ---
                logits = self.migration_agent.get_action(sub_bg_fake, sub_gf_fake)
                dist_m = Categorical(logits=logits)

                # 🌟 修复：同样使用 DGL 处理节点级别的 log_prob 汇总
                node_log_m = dist_m.log_prob(sub_a_m)
                sub_bg_fake.nodes['container'].data['log_m'] = node_log_m
                new_log_m = dgl.sum_nodes(sub_bg_fake, 'log_m', ntype='container')

                entropy_m = dist_m.entropy().mean()
                val_m_pred = self.migration_agent.get_value(sub_bg_real, sub_bg_fake, sub_a_p, sub_gf_fake).squeeze()

                ratio_m = torch.exp(new_log_m - sub_old_log_m)
                surr1_m = ratio_m * sub_adv_m
                surr2_m = torch.clamp(ratio_m, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * sub_adv_m

                val_m_clipped = sub_old_v_m + torch.clamp(val_m_pred - sub_old_v_m, -self.clip_ratio, self.clip_ratio)
                v_loss1_m = F.mse_loss(val_m_pred, sub_ret_m)
                v_loss2_m = F.mse_loss(val_m_clipped, sub_ret_m)
                critic_loss_m = 0.5 * torch.max(v_loss1_m, v_loss2_m)

                loss_m = -torch.min(surr1_m, surr2_m).mean() + critic_loss_m - 0.05 * entropy_m

                self.optimizer_m.zero_grad()
                loss_m.backward()
                torch.nn.utils.clip_grad_norm_(self.migration_agent.parameters(), 0.5)
                self.optimizer_m.step()

                loss_p_epoch += loss_p.item()
                loss_m_epoch += loss_m.item()
                ent_p_epoch += entropy_p.item()
                ent_m_epoch += entropy_m.item()
                update_counts += 1

        self.memory.clear()
        return loss_p_epoch / update_counts, loss_m_epoch / update_counts, ent_p_epoch / update_counts, ent_m_epoch / update_counts


# ==========================================================
# 3. 环境：原封不动，未删减任何代码
# ==========================================================
class IoVEnvironment:
    def __init__(self, bus_num=10):
        self.bus_num = bus_num
        self.perturb_range = 400.0 #将200m换成20km
        self.epsilon = 0.5
        self.privacy_module = LocationPrivacyModule(self.epsilon, 0.0, self.perturb_range, self.bus_num)

        self.num_es = setting.es_num
        self.activate_constraint = setting.activate_constraint
        self.variance = setting.variance

        self.norm_delay = WarmUpStandardizer(freeze_step=64000)
        self.norm_balance = WarmUpStandardizer(freeze_step=64000)
        self.norm_privacy = WarmUpStandardizer(freeze_step=64000)

        self._init_simulator()
        self.norm_params = {'cpu': 100.0, 'mem': 1024.0, 'data': 1000.0}
        self.in_feats_dict = {'container': 4, 'bus': 5, 'es': 6}

    def _init_simulator(self):
        self.init_bus()
        self.init_es()
        self.init_container()
        self.container_counts = [len(b.get_container_list()) for b in self.bus_list]
        self.total_containers = sum(self.container_counts)
        self.num_vehicles = len(self.bus_list)
        self.num_es = len(self.es_list)

    def init_bus(self):
        self.bus_list = [Bus(bus_id=i) for i in Util.get_bus_id_list(num=self.bus_num)]

    def init_es(self, mode="square"):
        max_longitude, max_latitude, min_longitude, min_latitude = Util.get_bus_list_range(self.bus_list, expand=True)
        border_len = max(max_longitude - min_longitude, max_latitude - min_latitude)
        expand_factor = 1.1
        expanded_border_len = border_len * expand_factor

        center_lng = (max_longitude + min_longitude) / 2
        center_lat = (max_latitude + min_latitude) / 2
        expanded_min_lng = center_lng - expanded_border_len / 2
        expanded_min_lat = center_lat - expanded_border_len / 2

        if self.num_es == 1:
            self.es_list = [ES(location=(center_lng, center_lat), ES_id=0, radius=expanded_border_len)]
        else:
            grid_size = int(math.ceil(math.sqrt(self.num_es)))
            cell_size = expanded_border_len / grid_size
            es_radius = math.sqrt(2) * cell_size * 0.6
            self.es_list = []
            for idx in range(self.num_es):
                row, col = idx // grid_size, idx % grid_size
                lng = expanded_min_lng + (col + 0.5) * cell_size
                lat = expanded_min_lat + (row + 0.5) * cell_size
                self.es_list.append(ES(location=(lng, lat), ES_id=idx, radius=es_radius))
        return self.es_list

    def init_container(self):
        taskDataLoader = TaskDataLoader()
        import random
        for tmp_bus in self.bus_list:
            container_list, task_dependency_list = taskDataLoader.getContainers()

            for c in container_list:
                random_es = random.choice(self.es_list)
                random_es.add_container(c)
                c.set_es(random_es)

            tmp_bus.set_container_list(container_list)
            tmp_bus.set_dependency_list(task_dependency_list)

    def _get_max_degree_offsets(self, lat, distance_m=200.0):
        lat_m_per_degree = 111320.0
        lng_m_per_degree = max(111320.0 * math.cos(math.radians(lat)), 1.0)
        return distance_m / lng_m_per_degree, distance_m / lat_m_per_degree

    def get_graph_state(self, is_fake=False, perturb_action=None):
        c_feats, b_feats, e_feats = [], [], []
        c_id_map = {}
        c_idx = 0

        for bus in self.bus_list:
            for c in bus.get_container_list():
                c_feats.append([
                    c.CPU / self.norm_params['cpu'], c.memory / self.norm_params['mem'],
                    c.data_size / self.norm_params['data'], c.input_data_size / self.norm_params['data']
                ])
                c_id_map[c.get_uid()] = c_idx
                c_idx += 1

        pre_es_ids = []
        for i, bus in enumerate(self.bus_list):
            cur_loc = bus.get_current_location()[0]
            real_pre_loc = bus.get_pre_location()[0]

            if is_fake and perturb_action is not None:
                px, py = perturb_action[i * 2], perturb_action[i * 2 + 1]
                norm = np.sqrt(px ** 2 + py ** 2)
                if norm > 1.0: px, py = px / norm, py / norm
                max_lng, max_lat = self._get_max_degree_offsets(real_pre_loc[1], self.perturb_range)
                fake_lng, fake_lat = real_pre_loc[0] + px * max_lng, real_pre_loc[1] + py * max_lat
                used_pre_loc = (fake_lng, fake_lat)
            else:
                used_pre_loc = (real_pre_loc[0], real_pre_loc[1])

            b_feats.append([
                cur_loc[0] / 180.0, cur_loc[1] / 90.0,
                used_pre_loc[0] / 180.0, used_pre_loc[1] / 90.0,
                float(bus.get_privacy())
            ])

            pre_es = self._get_belong_es(used_pre_loc)
            pre_es_ids.append(pre_es.get_id() if pre_es else -1)

        for es in self.es_list:
            e_feats.append([
                float(self._get_es_load(es)) / 100.0,
                float(getattr(es, 'CPU_utilization', 0)), float(getattr(es, 'memory_utilization', 0)),
                len(es.container_list) / 50.0,
                es.get_location()[0] / 180.0, es.get_location()[1] / 90.0
            ])

        dep_on_src, dep_on_dst = [], []
        cur_con_src, cur_con_dst = [], []
        pre_con_src, pre_con_dst = [], []
        dag_src, dag_dst = [], []

        c_idx = 0
        for b_idx, bus in enumerate(self.bus_list):
            c_es = self._get_belong_es(bus.get_current_location()[0])
            if c_es and 0 <= c_es.get_id() < self.num_es:
                cur_con_src.append(b_idx)
                cur_con_dst.append(c_es.get_id())

            if 0 <= pre_es_ids[b_idx] < self.num_es:
                pre_con_src.append(b_idx)
                pre_con_dst.append(pre_es_ids[b_idx])

            for c in bus.get_container_list():
                ces = c.get_es()
                if ces and 0 <= ces.get_id() < self.num_es:
                    dep_on_src.append(c_idx)
                    dep_on_dst.append(ces.get_id())
                c_idx += 1

            for dep in bus.get_dependency_list():
                d_type = dep[0]
                d_nodes = dep[1:].split('_')
                if len(d_nodes) >= 2:
                    t_id = f"{d_type}{d_nodes[0]}"
                    for j in range(1, len(d_nodes)):
                        s_id = f"{d_type}{d_nodes[j]}"
                        if s_id in c_id_map and t_id in c_id_map:
                            dag_src.append(c_id_map[s_id])
                            dag_dst.append(c_id_map[t_id])

        graph_data = {
            ('container', 'deployed_on', 'es'): (
                torch.tensor(dep_on_src, dtype=torch.long), torch.tensor(dep_on_dst, dtype=torch.long)),
            ('es', 'hosts', 'container'): (
                torch.tensor(dep_on_dst, dtype=torch.long), torch.tensor(dep_on_src, dtype=torch.long)),
            ('bus', 'current_connects', 'es'): (
                torch.tensor(cur_con_src, dtype=torch.long), torch.tensor(cur_con_dst, dtype=torch.long)),
            ('bus', 'predicted_connects', 'es'): (
                torch.tensor(pre_con_src, dtype=torch.long), torch.tensor(pre_con_dst, dtype=torch.long)),
            ('container', 'depends_on', 'container'): (
                torch.tensor(dag_src, dtype=torch.long), torch.tensor(dag_dst, dtype=torch.long))
        }

        bg = dgl.heterograph(graph_data, num_nodes_dict={
            'container': len(c_feats), 'bus': len(b_feats), 'es': len(e_feats)
        })

        bg.nodes['container'].data['feat'] = torch.tensor(c_feats, dtype=torch.float32)
        bg.nodes['bus'].data['feat'] = torch.tensor(b_feats, dtype=torch.float32)
        bg.nodes['es'].data['feat'] = torch.tensor(e_feats, dtype=torch.float32)

        global_feats = torch.tensor([
            float(self._get_all_delay()) / 1000.0,
            float(self._get_es_load_degree()) / 100.0,
            0.5
        ], dtype=torch.float32)

        return (bg, global_feats)

    def _calculate_dependency_distance(self):
        total_distance = 0.0
        grid_size = int(math.ceil(math.sqrt(max(self.num_es, 1))))

        for bus in self.bus_list:
            container_list = bus.get_container_list()
            for dep in bus.get_dependency_list():
                d_type = dep[0]
                d_nodes = dep[1:].split('_')

                if len(d_nodes) >= 2:
                    end_id = f"{d_type}{d_nodes[0]}"
                    end_container, _ = Util.get_item_and_index_by_id(end_id, container_list)

                    if end_container and end_container.get_es() != -1:
                        end_es_id = end_container.get_es().get_id()
                        end_r, end_c = end_es_id // grid_size, end_es_id % grid_size

                        for j in range(1, len(d_nodes)):
                            start_id = f"{d_type}{d_nodes[j]}"
                            start_container, _ = Util.get_item_and_index_by_id(start_id, container_list)

                            if start_container and start_container.get_es() != -1:
                                start_es_id = start_container.get_es().get_id()
                                start_r, start_c = start_es_id // grid_size, start_es_id % grid_size

                                dist = abs(end_r - start_r) + abs(end_c - start_c)
                                total_distance += dist

        return total_distance

    def step(self, perturb_action, migrate_action):
        privacy_entropy_sum = 0.0
        fake_locations = []
        for i, bus in enumerate(self.bus_list):
            px, py = perturb_action[i * 2], perturb_action[i * 2 + 1]
            norm = np.sqrt(px ** 2 + py ** 2)
            if norm > 1.0: px, py = px / norm, py / norm

            real_loc = bus.get_pre_location()[0]
            max_lng_deg, max_lat_deg = self._get_max_degree_offsets(real_loc[1], self.perturb_range)
            fake_lng, fake_lat = real_loc[0] + px * max_lng_deg, real_loc[1] + py * max_lat_deg
            fake_locations.append((fake_lng, fake_lat))
            dist_m = min(Util.get_distance_hav(real_loc[0], real_loc[1], fake_lng, fake_lat) * 1000, self.perturb_range)
            privacy_entropy_sum += self.privacy_module.location_privacy_entropy(dist_m, 0)

        avg_privacy_entropy = privacy_entropy_sum / max(self.num_vehicles, 1)

        m_bonus_dist = 0.0
        m_bonus_mig = 0.0

        c_idx = 0
        for bus in self.bus_list:
            bus_loc = bus.get_current_location()[0]
            container_list = bus.get_container_list()

            src_ids = set()
            dst_ids = set()
            for dep in bus.get_dependency_list():
                d_type = dep[0]
                d_nodes = dep[1:].split('_')
                if len(d_nodes) >= 2:
                    dst_id = f"{d_type}{d_nodes[0]}"
                    for j in range(1, len(d_nodes)):
                        src_id = f"{d_type}{d_nodes[j]}"
                        src_ids.add(src_id)
                        dst_ids.add(dst_id)

            all_c_ids = {c.get_uid() for c in container_list}
            start_nodes = all_c_ids - dst_ids
            end_nodes = all_c_ids - src_ids

            for container in container_list:
                c_uid = container.get_uid()
                target_es_id = migrate_action[c_idx]
                current_es = container.get_es()

                if 0 <= target_es_id < self.num_es:
                    target_es = self.es_list[target_es_id]

                    if c_uid in start_nodes or c_uid in end_nodes:
                        es_loc = target_es.get_location()
                        dist = Util.get_distance_hav(bus_loc[0], bus_loc[1], es_loc[0], es_loc[1]) * 1000
                        sigma = 5000.0
                        m_bonus_dist += math.exp(-(dist ** 2) / (2 * sigma ** 2)) * 0.5

                    if current_es != -1 and current_es.get_id() != target_es_id:
                        m_bonus_mig -= 0.01

                    if current_es != -1 and current_es != target_es:
                        current_es.remove_container(container)
                        target_es.add_container(container)
                        container.set_es(target_es)
                c_idx += 1

        dep_dist_current = self._calculate_dependency_distance()
        m_bonus_dep = -0.01 * dep_dist_current

        delay_real = float(self._get_all_delay())
        balance_real = float(self._get_es_load_degree())

        n_delay = self.norm_delay(delay_real)
        n_balance = self.norm_balance(balance_real)
        n_privacy = self.norm_privacy(avg_privacy_entropy)

        w1, w2, w3 = float(setting.w1), float(setting.w2), float(setting.w3)

        base_reward_m = -(w1 * n_delay + w2 * n_balance)
        base_reward_p = (w3 * n_privacy) - (w1 * n_delay + w2 * n_balance)

        tc = max(1, self.total_containers)
        m_dist_score = m_bonus_dist / tc
        m_dep_score = (m_bonus_dep / tc) * 30.0
        m_mig_score = (m_bonus_mig / tc) * 20.0

        reward_m = float(base_reward_m + m_dist_score + m_dep_score + m_mig_score)
        reward_p = float(base_reward_p)

        #obj_value = w3 * n_privacy - w1 * n_delay - w2 * n_balance  #训练的时候用归一化的，测试的时候用真实值

        obj_value = w3 * privacy_entropy_sum - w1 * delay_real - w2 * balance_real  #在测试的时候隐私不在用平均值而用每个车辆的隐私值相加

        for bus in self.bus_list: bus.update()

        info = {
            'delay': delay_real, 'balance': balance_real,'privacy_real':privacy_entropy_sum,
            'privacy_entropy': avg_privacy_entropy, 'obj_value': float(obj_value),
            'm_base': float(base_reward_m),
            'm_bonus_dist': float(m_dist_score),
            'm_bonus_dep': float(m_dep_score),
            'm_bonus_mig': float(m_mig_score),
            'n_delay': float(n_delay),
            'n_balance': float(n_balance),
            'n_privacy': float(n_privacy)
        }

        return self.get_graph_state(is_fake=False), reward_p, reward_m, info

    def _get_belong_es(self, location):
        for es in self.es_list:
            if es.is_in_range(location): return es
        return None

    def _get_es_load(self, es):
        return es.get_load() if hasattr(es, 'get_load') else Decimal(str(len(es.container_list)))

    def _get_all_delay(self):
        delay = sum(
            float(self._get_critical_path(node_list, task_dep)) for bus in self.bus_list for task_dep, node_list in
            [self._create_aov(bus)])
        return delay

    def _create_aov(self, candidate):
        candidate_es = self._get_belong_es(candidate.get_current_location()[0])
        container_list = candidate.get_container_list()
        tmp_dependency_list = candidate.get_dependency_list()
        task_dependency_list = []
        for dependency in tmp_dependency_list:
            tmp_type = dependency[0]
            num_list = dependency[1:].split("_")
            end_node = "{}{}".format(tmp_type, num_list[0])
            if len(num_list) > 1:
                for i in range(1, len(num_list)):
                    start_c_id = "{}{}".format(tmp_type, num_list[i])
                    start_container, _ = Util.get_item_and_index_by_id(start_c_id, container_list)
                    end_container, _ = Util.get_item_and_index_by_id(end_node, container_list)
                    task_dependency_list.append(
                        [start_c_id, end_node, Util.get_edge_value_c_to_c(start_container, end_container)])

        node_list = [x.get_uid() for x in container_list]
        temp_start_list = [edge[1] for edge in task_dependency_list]
        temp_end_list = [edge[0] for edge in task_dependency_list]

        start_node = [x for x in node_list if x not in temp_start_list]
        end_node = [x for x in node_list if x not in temp_end_list]

        for node in start_node:
            start_container, _ = Util.get_item_and_index_by_id(node, container_list)
            task_dependency_list.append(
                ["START", node, Util.get_edge_value_u_to_c(candidate, start_container, candidate_es, True)])
        for node in end_node:
            end_container, _ = Util.get_item_and_index_by_id(node, container_list)
            task_dependency_list.append(
                [node, "END", Util.get_edge_value_u_to_c(candidate, end_container, candidate_es, False)])

        node_list.extend(["END"])
        node_list.insert(0, "START")
        return task_dependency_list, node_list

    def _get_critical_path(self, node_list, task_dependency_list):
        rule = {'START': 0}
        end_list = ["START"]
        while True:
            for i in range(len(end_list) - 1, -1, -1):
                for dependency in task_dependency_list:
                    if dependency[0] == end_list[i] and dependency[1] != "END":
                        end_list.append(dependency[1])
                        rule[dependency[1]] = rule[end_list[i]] + 1
                end_list.remove(end_list[i])
            if len(end_list) == 0:
                rule["END"] = len(task_dependency_list) + 1
                break
        task_dependency_list = sorted(task_dependency_list, key=lambda a: rule[a[0]])
        node_list = sorted(node_list, key=lambda a: rule[a])

        ve_node_dict = {"START": Decimal(str(0))}
        for node in node_list:
            ve_tempnode_list = [ve_node_dict[edge[0]] + edge[2] for edge in task_dependency_list if node == edge[1]]
            ve_node_dict[node] = max(ve_tempnode_list) if len(ve_tempnode_list) > 0 else 0
        return ve_node_dict["END"]

    def _get_es_load_degree(self):
        load_degree = 0
        average_load, es_num = self.get_average_load()
        for es in self.es_list:
            if not self.activate_constraint or es.get_load() != 0:
                if self.variance:
                    load_degree += math.pow((Decimal(str(es.get_load())) - average_load), 2)
                else:
                    load_degree += abs((Decimal(str(es.get_load())) - average_load))
        return Decimal(math.pow(load_degree / es_num, 0.5) if self.variance else load_degree / es_num).quantize(
            Decimal('0.0000'))

    def get_average_load(self):
        all_load, activate_num = 0, 0
        for es in self.es_list:
            tmp_load = es.get_load()
            if tmp_load != 0:
                activate_num += 1
                all_load += tmp_load
        if self.activate_constraint:
            return Decimal(str(all_load)) / Decimal(str(activate_num)), activate_num
        else:
            return Decimal(str(all_load)) / Decimal(str(len(self.es_list))), len(self.es_list)


# ==========================================================
# 4. 主程序：解耦按 Episode 更新，严格执行 2048 步大缓冲区机制
# ==========================================================
if __name__ == '__main__':
    print("🚀 初始化 [WarmUp Z-Score 归一化 + Reward Shaping] MARL 车联网环境...")
    env = IoVEnvironment(bus_num=10)

    # 🌟 修复：实例化 Agent 时移除了所有写死的尺寸参数
    agent = MARL_Agent(env.in_feats_dict, lr=1e-4)

    total_episodes = 5000

    BUFFER_TARGET_STEPS = 1024
    collected_steps = 0  # 物理时间步计数器

    history = {
        'reward_p': [], 'reward_m': [], 'obj': [], 'delay': [], 'privacy': [], 'balance': [],
        'loss_p': [], 'loss_m': [], 'p_entropy': [], 'm_entropy': [],
        'm_bases': [], 'm_bonus_dists': [], 'm_bonus_deps': [], 'm_bonus_migs': [],
        'n_delays': [], 'n_balances': [], 'n_privacies': []
    }

    print("⚡ 开始 MARL 训练循环...")
    print(f"{'Ep':^4} | {'Obj_Val':^8} | {'Rew_P':^8} | {'Rew_M':^8} | {'Delay':^7} | {'Balance':^7} | {'Privacy':^7}")
    print("-" * 80)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs('results', exist_ok=True)

    # 预设基础算法指标值
    curr_loss_p, curr_loss_m, curr_ent_p, curr_ent_m = 0.0, 0.0, 1.3, 1.3

    for ep in range(total_episodes):

        env._init_simulator()
        real_state_obj = env.get_graph_state(is_fake=False)

        ep_stats = {
            'rew_p': 0, 'rew_m': 0, 'obj': 0, 'delay': 0, 'privacy': 0, 'balance': 0,
            'm_base': 0, 'm_b_dist': 0, 'm_b_dep': 0, 'm_b_mig': 0,
            'n_delay': 0, 'n_balance': 0, 'n_privacy': 0
        }

        steps_per_episode = setting.time_count

        for step in range(steps_per_episode):
            action_dict = agent.select_actions(real_state_obj, env)
            next_state_obj, reward_p, reward_m, info = env.step(action_dict['perturb_action'],
                                                                action_dict['migrate_action'])

            done = (step == steps_per_episode - 1)
            agent.store_transition(real_state_obj, action_dict['fake_state_obj'], action_dict, reward_p,
                                   reward_m, done)

            real_state_obj = next_state_obj
            collected_steps += 1

            ep_stats['rew_p'] += reward_p
            ep_stats['rew_m'] += reward_m
            ep_stats['obj'] += info['obj_value']
            ep_stats['delay'] += info['delay']
            ep_stats['privacy'] += info['privacy_entropy']
            ep_stats['balance'] += info['balance']

            ep_stats['m_base'] += info['m_base']
            ep_stats['m_b_dist'] += info['m_bonus_dist']
            ep_stats['m_b_dep'] += info['m_bonus_dep']
            ep_stats['m_b_mig'] += info['m_bonus_mig']

            ep_stats['n_delay'] += info['n_delay']
            ep_stats['n_balance'] += info['n_balance']
            ep_stats['n_privacy'] += info['n_privacy']

            if collected_steps >= BUFFER_TARGET_STEPS:
                print(f"\n📊 [Rollout Buffer 满员] 成功捕获 {collected_steps} 步多拓扑多环境样本。启动更新...")

                curr_loss_p, curr_loss_m, curr_ent_p, curr_ent_m = agent.update(
                    mini_batch_size=64,
                    ppo_epochs=4
                )

                collected_steps = 0

        history['reward_p'].append(ep_stats['rew_p'] / steps_per_episode)
        history['reward_m'].append(ep_stats['rew_m'] / steps_per_episode)
        history['obj'].append(ep_stats['obj'] / steps_per_episode)
        history['delay'].append(ep_stats['delay'] / steps_per_episode)
        history['privacy'].append(ep_stats['privacy'] / steps_per_episode)
        history['balance'].append(ep_stats['balance'] / steps_per_episode)

        history['m_bases'].append(ep_stats['m_base'] / steps_per_episode)
        history['m_bonus_dists'].append(ep_stats['m_b_dist'] / steps_per_episode)
        history['m_bonus_deps'].append(ep_stats['m_b_dep'] / steps_per_episode)
        history['m_bonus_migs'].append(ep_stats['m_b_mig'] / steps_per_episode)

        history['n_delays'].append(ep_stats['n_delay'] / steps_per_episode)
        history['n_balances'].append(ep_stats['n_balance'] / steps_per_episode)
        history['n_privacies'].append(ep_stats['n_privacy'] / steps_per_episode)

        history['loss_p'].append(curr_loss_p)
        history['loss_m'].append(curr_loss_m)
        history['p_entropy'].append(curr_ent_p)
        history['m_entropy'].append(curr_ent_m)

        if ep % 5 == 0:
            print(
                f"{ep:04d} | "
                f"{history['obj'][-1]:8.4f} | "
                f"{history['reward_p'][-1]:8.2f} | "
                f"{history['reward_m'][-1]:8.2f} | "
                f"{history['delay'][-1]:7.2f} | "
                f"{history['balance'][-1]:7.2f} | "
                f"{history['privacy'][-1]:7.4f}"
            )

    json_path = f"results/training_data_MARL_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"✅ 训练数据已保存为 JSON: {json_path}")

    # ==========================================
    # 画图 1：宏观物理指标展示
    # ==========================================
    plt.figure(figsize=(18, 16))
    metrics = [
        ('Global Objective (Maxmize)', history['obj'], 'purple'),
        ('Total Privacy Reward', history['reward_p'], 'blue'),
        ('Total Migration Reward', history['reward_m'], 'teal'),
        ('Avg Delay', history['delay'], 'red'),
        ('Avg Load Balance', history['balance'], 'orange'),
        ('Avg Privacy', history['privacy'], 'green'),
        ('Migration Loss', history['loss_m'], 'brown'),
        ('Migration Policy Entropy', history['m_entropy'], 'magenta')
    ]

    for i, (title, data, color) in enumerate(metrics, 1):
        plt.subplot(4, 2, i)
        plt.plot(data, alpha=0.3, color=color)
        if len(data) > 0:
            smoothed = [data[0]]
            for val in data[1:]: smoothed.append(smoothed[-1] * 0.85 + val * 0.15)
            plt.plot(smoothed, color=color, linewidth=2)
        plt.title(title)
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    img_path1 = f"results/training_curves_MARL_{timestamp}.png"
    plt.savefig(img_path1, dpi=300)

    # ==========================================
    # 画图 2：7图矩阵
    # ==========================================
    plt.figure(figsize=(20, 16))
    sub_metrics = [
        ('Migration Base (System Penalty)', history['m_bases'], 'red'),
        ('Migration Bonus: Distance Score', history['m_bonus_dists'], 'green'),
        ('Migration Penalty: Dependency Aggregation (Delta)', history['m_bonus_deps'], 'orange'),
        ('Migration Penalty: Migration Activation', history['m_bonus_migs'], 'purple'),
        ('Normalized Delay (WarmUp Z-Score)', history['n_delays'], 'brown'),
        ('Normalized Balance (WarmUp Z-Score)', history['n_balances'], 'olive'),
        ('Normalized Privacy (WarmUp Z-Score)', history['n_privacies'], 'magenta')
    ]

    for i, (title, data, color) in enumerate(sub_metrics, 1):
        plt.subplot(4, 2, i)
        plt.plot(data, alpha=0.4, color=color)
        if len(data) > 0:
            smoothed = [data[0]]
            for val in data[1:]: smoothed.append(smoothed[-1] * 0.90 + val * 0.10)
            plt.plot(smoothed, color=color, linewidth=2)
        plt.title(title)
        plt.xlabel("Episodes")
        plt.ylabel("Avg Value")
        plt.grid(True, alpha=0.3)

    plt.suptitle("Reward Shaping Components & Normalized Metrics", fontsize=18)
    plt.tight_layout()
    img_path2 = f"results/reward_shaping_and_normalized_{timestamp}.png"
    plt.savefig(img_path2, dpi=300)
    print(f"✅ 子奖励与归一化矩阵图已单独保存为: {img_path2}")

    print("💾 正在保存模型参数与归一化天平...")
    model_save_dir = "models"
    os.makedirs(model_save_dir, exist_ok=True)

    privacy_model_path = os.path.join(model_save_dir, f"privacy_agent_{timestamp}.pth")
    migration_model_path = os.path.join(model_save_dir, f"migration_agent_{timestamp}.pth")

    torch.save(agent.privacy_agent.cpu().state_dict(), privacy_model_path)
    torch.save(agent.migration_agent.cpu().state_dict(), migration_model_path)

    # 🌟🌟🌟 新增：保存冰冻后的 Z-score 参数 🌟🌟🌟
    z_score_params = {
        'delay': {'mean': env.norm_delay.mean, 'std': env.norm_delay._cached_std},
        'balance': {'mean': env.norm_balance.mean, 'std': env.norm_balance._cached_std},
        'privacy': {'mean': env.norm_privacy.mean, 'std': env.norm_privacy._cached_std}
    }
    z_score_path = os.path.join(model_save_dir, f"z_score_params_{timestamp}.json")
    with open(z_score_path, 'w', encoding='utf-8') as f:
        json.dump(z_score_params, f, indent=4, ensure_ascii=False)

    print(f"✅ 模型保存成功，时间戳为: {timestamp}")
    print(f"✅ Z-Score 冻结参数已保存为 JSON: {z_score_path}")
    print(f"   (后续启发式算法评测时，请务必加载此文件以对齐评价标准！)")