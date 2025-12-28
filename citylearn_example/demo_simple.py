"""
CityLearn 强化学习演示 - 简化版
使用 SimpleBuildingEnv 进行训练，更容易展示 RL vs Baseline 的效果

核心任务：
- 控制建筑 HVAC 和电池储能系统
- 最小化电力成本
- 维持室内温度舒适度 (20-24°C)
- 减少峰值电网负荷

算法：SAC (Soft Actor-Critic)
- 适合连续动作空间
- 自动熵调节
- 样本效率高
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SACNetwork(nn.Module):
    """SAC Actor-Critic 网络"""
    
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_log_std = nn.Linear(hidden_dim, action_dim)
        
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.LOG_STD_MIN = -20
        self.LOG_STD_MAX = 2
    
    def get_action(self, state, deterministic=False):
        features = self.encoder(state)
        mean = self.actor_mean(features)
        log_std = torch.clamp(self.actor_log_std(features), self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = torch.exp(log_std)
        
        if deterministic:
            return torch.tanh(mean)
        else:
            normal = torch.distributions.Normal(mean, std)
            return torch.tanh(normal.rsample())
    
    def get_action_and_log_prob(self, state):
        features = self.encoder(state)
        mean = self.actor_mean(features)
        log_std = torch.clamp(self.actor_log_std(features), self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = torch.exp(log_std)
        
        normal = torch.distributions.Normal(mean, std)
        x = normal.rsample()
        action = torch.tanh(x)
        log_prob = normal.log_prob(x) - torch.log(1 - action.pow(2) + 1e-6)
        return action, log_prob.sum(-1, keepdim=True)
    
    def get_q_values(self, state, action):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class SACAgent:
    """SAC 智能体"""
    
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, tau=0.005,
                 alpha=0.2, buffer_size=100000, batch_size=256, hidden_dim=256,
                 auto_alpha=True, device='cpu'):
        
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.batch_size = batch_size
        self.device = device
        self.auto_alpha = auto_alpha
        self.target_entropy = -float(action_dim)
        
        self.network = SACNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_network = SACNetwork(state_dim, action_dim, hidden_dim).to(device)
        self.target_network.load_state_dict(self.network.state_dict())
        
        self.actor_optimizer = optim.Adam(
            list(self.network.encoder.parameters()) + 
            list(self.network.actor_mean.parameters()) + 
            list(self.network.actor_log_std.parameters()),
            lr=lr
        )
        self.critic_optimizer = optim.Adam(
            list(self.network.q1.parameters()) + 
            list(self.network.q2.parameters()),
            lr=lr
        )
        
        if auto_alpha:
            self.log_alpha = torch.tensor(np.log(alpha), dtype=torch.float32, 
                                          requires_grad=True, device=device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lr)
        
        self.buffer = ReplayBuffer(buffer_size)
    
    def select_action(self, state, deterministic=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action = self.network.get_action(state, deterministic)
        return action.cpu().numpy()[0]
    
    def store_transition(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)
    
    def train(self):
        if len(self.buffer) < self.batch_size:
            return None
        
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # Critic update
        with torch.no_grad():
            next_actions, next_log_probs = self.network.get_action_and_log_prob(next_states)
            target_q1, target_q2 = self.target_network.get_q_values(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_probs
            target_value = rewards + (1 - dones) * self.gamma * target_q
        
        current_q1, current_q2 = self.network.get_q_values(states, actions)
        critic_loss = nn.MSELoss()(current_q1, target_value) + nn.MSELoss()(current_q2, target_value)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # Actor update
        new_actions, log_probs = self.network.get_action_and_log_prob(states)
        q1, q2 = self.network.get_q_values(states, new_actions)
        actor_loss = (self.alpha * log_probs - torch.min(q1, q2)).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Alpha update
        if self.auto_alpha:
            alpha_loss = -(self.log_alpha * (log_probs.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            self.alpha = float(self.log_alpha.detach().exp().cpu().item())
        
        # Soft update
        for param, target_param in zip(self.network.parameters(), self.target_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        return {'critic_loss': critic_loss.item(), 'actor_loss': actor_loss.item()}
    
    def save(self, path):
        torch.save({
            'network': self.network.state_dict(),
            'target_network': self.target_network.state_dict(),
        }, path)
    
    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.network.load_state_dict(checkpoint['network'])
        self.target_network.load_state_dict(checkpoint['target_network'])


class SimpleBuildingEnv:
    """
    简化的建筑能源管理环境
    
    状态空间 (7维):
    - hour: 当前小时 (归一化)
    - outdoor_temp: 室外温度 (归一化)
    - solar: 太阳辐射 (归一化)
    - price: 电价
    - indoor_temp: 室内温度 (归一化)
    - battery_soc: 电池状态
    - hvac_power: HVAC功率 (占位)
    
    动作空间 (2维):
    - hvac_delta: HVAC温度设定点调整 [-1, 1] -> [-3, 3]°C
    - battery_rate: 电池充放电率 [-1, 1]
    """
    
    def __init__(self, num_hours=24*7):
        self.num_hours = num_hours
        self.state_dim = 7
        self.action_dim = 2

        # 独立随机源：确保不同 env 实例之间互不干扰，且可复现实验
        self.rng: np.random.Generator | None = None
        
        # 参数
        self.battery_capacity = 10.0  # kWh
        self.max_hvac_power = 5.0     # kW
        self.target_temp = 22.0       # 目标温度
        self.comfort_min = 20.0
        self.comfort_max = 24.0
        
        self.reset()
    
    def reset(self, seed=None):
        # 使用独立 RNG，避免全局 np.random 导致 Baseline/SAC 天气轨迹不一致
        if seed is None:
            self.rng = np.random.default_rng()
        else:
            self.rng = np.random.default_rng(int(seed))
        
        self.current_hour = 0
        self.indoor_temp = 22.0 + float(self.rng.normal(0, 0.5))
        self.battery_soc = 0.5
        self.total_cost = 0
        self.total_discomfort = 0
        self.peak_grid = 0
        
        return self._get_state()
    
    def _get_weather(self, hour):
        """获取天气数据 (模拟)"""
        if self.rng is None:
            self.rng = np.random.default_rng()

        day_hour = hour % 24
        
        # 室外温度: 夜间15°C, 午间30°C
        outdoor_temp = 22 + 8 * np.sin(2 * np.pi * (day_hour - 6) / 24)
        outdoor_temp += float(self.rng.normal(0, 1.5))
        
        # 太阳辐射
        if 6 <= day_hour <= 18:
            solar = max(0, np.sin(np.pi * (day_hour - 6) / 12)) * 800
        else:
            solar = 0
        solar = max(0, solar + float(self.rng.normal(0, 30)))
        
        # 电价 (峰谷电价)
        if 8 <= day_hour <= 22:  # 高峰
            price = 0.25 + 0.1 * np.sin(2 * np.pi * (day_hour - 14) / 8)
        else:  # 低谷
            price = 0.08
        
        return outdoor_temp, solar, price
    
    def _get_state(self):
        hour = self.current_hour % 24
        outdoor_temp, solar, price = self._get_weather(self.current_hour)
        
        return np.array([
            hour / 24,                    # 归一化小时
            outdoor_temp / 40,            # 归一化温度
            solar / 1000,                 # 归一化辐射
            price,                        # 电价
            self.indoor_temp / 30,        # 室内温度
            self.battery_soc,             # 电池状态
            0                             # HVAC占位
        ], dtype=np.float32)
    
    def step(self, action):
        # 解析动作
        hvac_delta = float(action[0]) * 3  # [-3, 3]°C
        charge_rate = float(action[1])     # [-1, 1]
        
        outdoor_temp, solar, price = self._get_weather(self.current_hour)
        
        # 目标温度
        target_temp = self.target_temp + hvac_delta
        
        # HVAC 功率计算 (需要更多能量来控温)
        temp_diff = target_temp - self.indoor_temp
        hvac_power = abs(temp_diff) * 1.2 + 0.3  # 最低运行功率
        hvac_power = min(hvac_power, self.max_hvac_power)
        
        # 室内温度变化
        # 热传导 + HVAC调节
        self.indoor_temp += (outdoor_temp - self.indoor_temp) * 0.08
        self.indoor_temp += np.sign(temp_diff) * hvac_power * 0.4
        self.indoor_temp = np.clip(self.indoor_temp, 10, 40)
        
        # 电池充放电
        battery_power = charge_rate * 2.0  # ±2 kW
        new_soc = self.battery_soc + battery_power / self.battery_capacity
        new_soc = np.clip(new_soc, 0, 1)
        actual_battery_power = (new_soc - self.battery_soc) * self.battery_capacity
        self.battery_soc = new_soc
        
        # 太阳能发电 (小型屋顶太阳能)
        solar_power = solar * 0.001  # 约0.8kW峰值
        
        # 电网功率 (HVAC是主要负载)
        grid_power = hvac_power + actual_battery_power - solar_power
        
        # 电力成本 (包含基础负载)
        base_load = 0.5  # 基础用电 0.5kW
        cost = max(0, grid_power + base_load) * price
        self.total_cost += cost
        
        # 舒适度惩罚
        discomfort = 0
        if self.indoor_temp < self.comfort_min:
            discomfort = (self.comfort_min - self.indoor_temp) ** 2
        elif self.indoor_temp > self.comfort_max:
            discomfort = (self.indoor_temp - self.comfort_max) ** 2
        self.total_discomfort += discomfort
        
        # 峰值记录
        self.peak_grid = max(self.peak_grid, grid_power)
        
        # 奖励设计 (平衡成本和舒适度)
        reward = -cost * 1.5                    # 成本惩罚
        reward -= discomfort * 1.0              # 舒适度惩罚 (加大权重)
        reward -= max(0, grid_power - 3) * 0.2  # 峰值惩罚
        
        # 舒适度奖励 (温度在舒适区内给予奖励)
        if self.comfort_min <= self.indoor_temp <= self.comfort_max:
            reward += 0.1
        
        # 奖励缩放到合理范围
        reward = np.clip(reward, -5, 1)
        
        self.current_hour += 1
        done = self.current_hour >= self.num_hours
        
        info = {
            'cost': cost,
            'indoor_temp': self.indoor_temp,
            'battery_soc': self.battery_soc,
            'grid_power': grid_power,
            'discomfort': discomfort,
            'outdoor_temp': outdoor_temp,
            'price': price,
        }
        
        return self._get_state(), reward, done, info


class RuleBasedController:
    """规则基控制器 (Baseline)"""
    
    def __init__(self):
        self.target_temp = 22.0
    
    def select_action(self, state, deterministic=True):
        hour = state[0] * 24
        price = state[3]
        indoor_temp = state[4] * 30
        battery_soc = state[5]
        
        # HVAC: 简单的开关控制
        if indoor_temp < 20:
            hvac_delta = 0.3
        elif indoor_temp > 24:
            hvac_delta = -0.3
        else:
            hvac_delta = 0
        
        # 电池: 低谷充电，高峰放电
        if price < 0.15 and battery_soc < 0.9:
            charge_rate = 0.5
        elif price > 0.25 and battery_soc > 0.2:
            charge_rate = -0.5
        else:
            charge_rate = 0
        
        return np.array([hvac_delta, charge_rate], dtype=np.float32)


def evaluate_agent(agent, env_class, num_hours=24*7, episodes=5, deterministic=True):
    """评估智能体"""
    costs = []
    discomforts = []
    peaks = []
    temps = []
    
    for ep in range(episodes):
        env = env_class(num_hours=num_hours)
        state = env.reset(seed=ep * 100)
        ep_temps = []
        
        while True:
            action = agent.select_action(state, deterministic=deterministic)
            next_state, _, done, info = env.step(action)
            ep_temps.append(info['indoor_temp'])
            state = next_state
            if done:
                break
        
        costs.append(env.total_cost)
        discomforts.append(env.total_discomfort)
        peaks.append(env.peak_grid)
        temps.append(np.mean(ep_temps))
    
    return {
        'cost_mean': np.mean(costs),
        'cost_std': np.std(costs),
        'discomfort_mean': np.mean(discomforts),
        'discomfort_std': np.std(discomforts),
        'peak_mean': np.mean(peaks),
        'avg_temp': np.mean(temps),
    }


def train_demo(num_episodes=150, num_hours=24*7, seed=42):
    """训练演示"""
    print("=" * 70)
    print("🏢 建筑能源管理 - SAC 强化学习演示")
    print("=" * 70)
    
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n📌 设备: {device}")
    
    env = SimpleBuildingEnv(num_hours=num_hours)
    
    print(f"\n📊 环境信息:")
    print(f"   - 状态维度: {env.state_dim}")
    print(f"   - 动作维度: {env.action_dim}")
    print(f"   - 每轮时长: {num_hours} 小时 ({num_hours//24} 天)")
    print(f"   - 舒适温度区间: {env.comfort_min}-{env.comfort_max}°C")
    
    # 评估 Baseline
    print("\n📏 评估 Baseline (规则控制器)...")
    baseline = RuleBasedController()
    baseline_metrics = evaluate_agent(baseline, SimpleBuildingEnv, num_hours, episodes=5)
    print(f"   Baseline 电费: ${baseline_metrics['cost_mean']:.2f}")
    print(f"   Baseline 舒适度违规: {baseline_metrics['discomfort_mean']:.2f}")
    print(f"   Baseline 峰值负荷: {baseline_metrics['peak_mean']:.2f} kW")
    
    # 创建 SAC 智能体
    agent = SACAgent(
        env.state_dim, env.action_dim,
        lr=3e-4, gamma=0.99, tau=0.005,
        alpha=0.2, buffer_size=100000,
        batch_size=128, hidden_dim=256,
        auto_alpha=True, device=device
    )
    
    history = {
        'rewards': [],
        'costs': [],
        'discomforts': [],
        'temps': [],
    }
    
    print(f"\n🚀 开始训练 SAC (共 {num_episodes} 轮)...")
    print("-" * 70)
    
    for episode in range(num_episodes):
        env = SimpleBuildingEnv(num_hours=num_hours)
        state = env.reset(seed=episode)
        ep_reward = 0
        ep_temps = []
        
        while True:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.train()
            
            ep_reward += reward
            ep_temps.append(info['indoor_temp'])
            state = next_state
            
            if done:
                break
        
        history['rewards'].append(ep_reward)
        history['costs'].append(env.total_cost)
        history['discomforts'].append(env.total_discomfort)
        history['temps'].append(np.mean(ep_temps))
        
        if (episode + 1) % 20 == 0:
            avg_cost = np.mean(history['costs'][-20:])
            avg_discomfort = np.mean(history['discomforts'][-20:])
            improvement = (baseline_metrics['cost_mean'] - avg_cost) / baseline_metrics['cost_mean'] * 100
            print(f"Episode {episode+1:3d}/{num_episodes} | "
                  f"Cost: ${avg_cost:.2f} ({improvement:+.1f}% vs baseline) | "
                  f"Discomfort: {avg_discomfort:.2f}")
    
    print("-" * 70)
    
    # 最终评估
    print("\n📈 最终评估 (确定性策略)...")
    sac_metrics = evaluate_agent(agent, SimpleBuildingEnv, num_hours, episodes=10)
    
    # 保存模型
    os.makedirs('checkpoints', exist_ok=True)
    agent.save('checkpoints/demo_sac.pt')

    # 保存可复现实验的结构化结果（用于教材可视化脚本）
    os.makedirs('artifacts', exist_ok=True)
    run_payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "episodes": int(num_episodes),
            "hours": int(num_hours),
            "seed": int(seed),
            "algo": "SAC",
            "env": "SimpleBuildingEnv (CityLearn-inspired)",
        },
        "baseline_metrics": baseline_metrics,
        "sac_metrics": sac_metrics,
        "history": history,
    }
    with open('artifacts/demo_simple_last_run.json', 'w', encoding='utf-8') as f:
        json.dump(run_payload, f, ensure_ascii=False, indent=2)
    
    # 打印对比结果
    print("\n" + "=" * 70)
    print("📊 SAC vs Baseline 对比结果")
    print("=" * 70)
    
    cost_improvement = (baseline_metrics['cost_mean'] - sac_metrics['cost_mean']) / baseline_metrics['cost_mean'] * 100
    discomfort_improvement = (baseline_metrics['discomfort_mean'] - sac_metrics['discomfort_mean']) / max(baseline_metrics['discomfort_mean'], 0.01) * 100
    peak_improvement = (baseline_metrics['peak_mean'] - sac_metrics['peak_mean']) / baseline_metrics['peak_mean'] * 100
    
    print(f"\n{'指标':<15} {'Baseline':>12} {'SAC':>12} {'改进':>12}")
    print("-" * 55)
    print(f"{'电力成本 ($)':<15} {baseline_metrics['cost_mean']:>12.2f} {sac_metrics['cost_mean']:>12.2f} {cost_improvement:>+11.1f}%")
    print(f"{'舒适度违规':<15} {baseline_metrics['discomfort_mean']:>12.2f} {sac_metrics['discomfort_mean']:>12.2f} {discomfort_improvement:>+11.1f}%")
    print(f"{'峰值负荷 (kW)':<15} {baseline_metrics['peak_mean']:>12.2f} {sac_metrics['peak_mean']:>12.2f} {peak_improvement:>+11.1f}%")
    print(f"{'平均温度 (°C)':<15} {baseline_metrics['avg_temp']:>12.1f} {sac_metrics['avg_temp']:>12.1f}")
    print("-" * 55)
    
    if cost_improvement > 5:
        print(f"\n✅ SAC 成功优于 Baseline！电费节省 {cost_improvement:.1f}%")
    elif cost_improvement > 0:
        print(f"\n⚠️ SAC 略优于 Baseline，电费节省 {cost_improvement:.1f}%")
    else:
        print(f"\n❌ SAC 未能超越 Baseline")
    
    print(f"\n💾 模型已保存: checkpoints/demo_sac.pt")
    print(f"💾 实验记录已保存: artifacts/demo_simple_last_run.json")
    
    return agent, history, baseline_metrics, sac_metrics


def plot_results(history, baseline_metrics, sac_metrics, save_path='plots/demo_building_results.png'):
    """绘制结果"""
    os.makedirs('plots', exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Building Energy Management: SAC vs Rule-Based Baseline', fontsize=14, fontweight='bold')
    
    episodes = range(1, len(history['rewards']) + 1)
    window = 10
    
    # 1. Training Rewards
    ax = axes[0, 0]
    ax.plot(episodes, history['rewards'], 'b-', alpha=0.3, linewidth=1)
    if len(history['rewards']) >= window:
        smoothed = np.convolve(history['rewards'], np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(episodes)+1), smoothed, 'b-', linewidth=2, label='Smoothed')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward')
    ax.set_title('Training Rewards')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Cost Comparison
    ax = axes[0, 1]
    ax.plot(episodes, history['costs'], 'r-', alpha=0.3, linewidth=1)
    if len(history['costs']) >= window:
        smoothed = np.convolve(history['costs'], np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(episodes)+1), smoothed, 'r-', linewidth=2)
    ax.axhline(y=baseline_metrics['cost_mean'], color='black', linestyle='--', 
               label=f'Baseline (${baseline_metrics["cost_mean"]:.2f})', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Cost ($)')
    ax.set_title('Electricity Cost (Lower is Better)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Temperature Control
    ax = axes[1, 0]
    ax.plot(episodes, history['temps'], 'g-', alpha=0.5, linewidth=1)
    if len(history['temps']) >= window:
        smoothed = np.convolve(history['temps'], np.ones(window)/window, mode='valid')
        ax.plot(range(window, len(episodes)+1), smoothed, 'g-', linewidth=2)
    ax.axhline(y=22, color='red', linestyle='--', label='Target (22°C)', linewidth=2)
    ax.fill_between(episodes, 20, 24, alpha=0.2, color='green', label='Comfort Zone')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Avg Temperature (°C)')
    ax.set_title('Indoor Temperature Control')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(18, 28)
    
    # 4. Final Comparison Bar Chart
    ax = axes[1, 1]
    metrics = ['Cost ($)', 'Discomfort', 'Peak (kW)']
    baseline_vals = [baseline_metrics['cost_mean'], baseline_metrics['discomfort_mean'], baseline_metrics['peak_mean']]
    sac_vals = [sac_metrics['cost_mean'], sac_metrics['discomfort_mean'], sac_metrics['peak_mean']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, baseline_vals, width, label='Baseline (RBC)', color='gray', alpha=0.7)
    bars2 = ax.bar(x + width/2, sac_vals, width, label='SAC Agent', color='green', alpha=0.7)
    
    ax.set_ylabel('Value')
    ax.set_title('Final Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}', xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 训练曲线已保存: {save_path}")
    
    return fig


def plot_simulation(agent, baseline, num_days=3, save_path='plots/demo_simulation.png'):
    """绘制一段时间的模拟对比"""
    os.makedirs('plots', exist_ok=True)
    
    num_hours = 24 * num_days
    
    # Run SAC
    env_sac = SimpleBuildingEnv(num_hours=num_hours)
    state = env_sac.reset(seed=999)
    sac_data = {'temps': [], 'prices': [], 'battery': [], 'grid': [], 'outdoor': []}
    
    while True:
        action = agent.select_action(state, deterministic=True)
        next_state, _, done, info = env_sac.step(action)
        sac_data['temps'].append(info['indoor_temp'])
        sac_data['prices'].append(info['price'])
        sac_data['battery'].append(info['battery_soc'])
        sac_data['grid'].append(info['grid_power'])
        sac_data['outdoor'].append(info['outdoor_temp'])
        state = next_state
        if done:
            break
    
    # Run Baseline
    env_baseline = SimpleBuildingEnv(num_hours=num_hours)
    state = env_baseline.reset(seed=999)
    baseline_data = {'temps': [], 'battery': [], 'grid': []}
    
    while True:
        action = baseline.select_action(state)
        next_state, _, done, info = env_baseline.step(action)
        baseline_data['temps'].append(info['indoor_temp'])
        baseline_data['battery'].append(info['battery_soc'])
        baseline_data['grid'].append(info['grid_power'])
        state = next_state
        if done:
            break
    
    hours = range(num_hours)
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(f'{num_days}-Day Simulation: SAC vs Baseline', fontsize=14, fontweight='bold')
    
    # 1. Temperature
    ax = axes[0]
    ax.plot(hours, sac_data['outdoor'], 'b--', alpha=0.5, label='Outdoor')
    ax.plot(hours, baseline_data['temps'], 'gray', linewidth=1.5, label='Baseline Indoor')
    ax.plot(hours, sac_data['temps'], 'r-', linewidth=2, label='SAC Indoor')
    ax.fill_between(hours, 20, 24, alpha=0.2, color='green', label='Comfort Zone')
    ax.axhline(y=22, color='black', linestyle=':', alpha=0.5)
    ax.set_ylabel('Temperature (°C)')
    ax.set_title('Temperature Control')
    ax.legend(loc='upper right')
    ax.set_ylim(15, 35)
    ax.grid(True, alpha=0.3)
    
    # 2. Electricity Price
    ax = axes[1]
    ax.fill_between(hours, 0, sac_data['prices'], alpha=0.5, color='orange', label='Price')
    ax.set_ylabel('Price ($/kWh)')
    ax.set_title('Electricity Price (Peak/Off-peak)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Battery SOC
    ax = axes[2]
    ax.plot(hours, baseline_data['battery'], 'gray', linewidth=1.5, label='Baseline')
    ax.plot(hours, sac_data['battery'], 'blue', linewidth=2, label='SAC')
    ax.set_ylabel('Battery SOC')
    ax.set_title('Battery State of Charge')
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    
    # 4. Grid Power
    ax = axes[3]
    ax.plot(hours, baseline_data['grid'], 'gray', linewidth=1.5, label='Baseline', alpha=0.7)
    ax.plot(hours, sac_data['grid'], 'green', linewidth=2, label='SAC')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel('Grid Power (kW)')
    ax.set_xlabel('Hour')
    ax.set_title('Grid Power (Positive=Import, Negative=Export)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add day markers
    for i in range(1, num_days):
        for ax in axes:
            ax.axvline(x=i*24, color='gray', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"📊 模拟对比图已保存: {save_path}")
    
    # Print summary
    print(f"\n📋 {num_days}天模拟总结:")
    print(f"   Baseline 电费: ${env_baseline.total_cost:.2f}")
    print(f"   SAC 电费: ${env_sac.total_cost:.2f}")
    saving = (env_baseline.total_cost - env_sac.total_cost) / env_baseline.total_cost * 100
    print(f"   节省: {saving:.1f}%")
    
    return fig


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Building Energy Management RL Demo')
    parser.add_argument('--episodes', type=int, default=150, help='训练轮数')
    parser.add_argument('--hours', type=int, default=168, help='每轮时长 (168=1周)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    # 训练
    agent, history, baseline_metrics, sac_metrics = train_demo(
        num_episodes=args.episodes,
        num_hours=args.hours,
        seed=args.seed,
    )
    
    # 绘图
    plot_results(history, baseline_metrics, sac_metrics)
    
    # 模拟对比
    baseline = RuleBasedController()
    plot_simulation(agent, baseline, num_days=3)
    
    print("\n✅ 演示完成！")
