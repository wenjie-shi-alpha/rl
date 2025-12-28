# 建筑能源管理强化学习示例

基于简化建筑能耗环境 `SimpleBuildingEnv`，使用 Soft Actor-Critic (SAC) 算法进行训练，实现电费优化与舒适度控制。

## 项目结构

```
rl/
├── requirements.txt                # Python 依赖
├── citylearn_example/
│   ├── demo_simple.py              # 核心脚本：环境定义、SAC 训练与评估
│   ├── make_textbook_figures.py    # 生成教材排版用图
│   ├── textbook_citylearn_rl.md    # 教材正文（Markdown）
│   ├── checkpoints/
│   │   └── demo_sac.pt             # 训练好的 SAC 模型
│   ├── artifacts/
│   │   └── demo_simple_last_run.json  # 实验记录
│   └── plots/                      # 生成的图像
│       ├── textbook_learning_curve.png
│       ├── textbook_metrics.png
│       ├── textbook_ts_price.png
│       ├── textbook_ts_temperature.png
│       └── textbook_ts_cumcost.png
```

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 训练 SAC 智能体

```bash
cd citylearn_example
python demo_simple.py --episodes 150 --hours 168 --seed 42
```

训练结束后模型保存到 `checkpoints/demo_sac.pt`，实验记录保存到 `artifacts/demo_simple_last_run.json`。

### 3. 生成教材排版图

```bash
cd citylearn_example
python make_textbook_figures.py \
  --artifact artifacts/demo_simple_last_run.json \
  --checkpoint checkpoints/demo_sac.pt \
  --rollout_days 7 \
  --rollout_seed 999
```

生成的图像位于 `plots/` 目录。

## 环境说明

`SimpleBuildingEnv` 的设计参考 CityLearn Challenge 2022 数据集 (`citylearn_challenge_2022_phase_1`)，在教学演示场景下做了以下简化：

1. **场景规模**：由建筑群简化为单建筑控制
2. **外部扰动**：使用参数化日周期 + 随机噪声生成室外温度、太阳辐射与电价
3. **观测/动作**：7 维状态，2 维连续动作
4. **动力学**：一阶热模型 + 线性电池能量守恒
5. **奖励**：电费 + 舒适度 + 峰值惩罚的加权组合

详见 [citylearn_example/textbook_citylearn_rl.md](citylearn_example/textbook_citylearn_rl.md)。

## 主要结果

| 策略 | 电费 ($) | 舒适度违规 | 峰值负荷 (kW) |
|------|---------|-----------|--------------|
| 基线策略 (RBC) | 26.90 | 0.00 | 2.67 |
| SAC | 13.18 | 0.02 | 2.32 |

SAC 相比基线策略电费下降约 **51%**，同时保持舒适度基本不违规。

## 依赖

- Python 3.10+
- PyTorch
- NumPy / Matplotlib

完整列表见 `requirements.txt`。

可视化结果保存在 `plots/` 目录。

## 许可证

MIT License
