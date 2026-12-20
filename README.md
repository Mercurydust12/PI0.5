# $\pi_{0.5}$ (PI05) VLA 在 LIBERO 上的单卡 24G 全链路基准测试与微调范式实证研究

[![Model](https://img.shields.io/badge/VLA-%CF%800.5%20(4.14B)-blue.svg)](https://github.com/Physical-Intelligence/openpi)
[![Framework](https://img.shields.io/badge/Framework-LeRobot%200.7.2-green.svg)](https://github.com/huggingface/lerobot)
[![Benchmark](https://img.shields.io/badge/Benchmark-LIBERO%20(MuJoCo)-orange.svg)](https://github.com/Lifelong-Robot-Learning/LIBERO)
[![Hardware](https://img.shields.io/badge/GPU-Single%20NVIDIA%20A10%2024GB-76b900.svg)]()

本项目在**单张 24 GB NVIDIA A10 GPU** 上，基于 `LeRobot 0.7.2` 与 `LIBERO`（MuJoCo 闭环物理仿真）对 **$\pi_{0.5}$（4.14B 参数，3B PaliGemma VLM + 300M 流匹配动作专家）** 开展了系统性的三阶段实证研究，打通了 **“推理部署加速 $\rightarrow$ 多模态 OOD 鲁棒性体检 $\rightarrow$ 单卡 24G 微调范式横评与闭环验收”** 的完整研究闭环。

---

## 核心发现速览（TL;DR）

| 研究阶段 | 实验规模 | 核心量化发现 | 关键工程启示 |
| :--- | :---: | :--- | :--- |
| **阶段一：推理加速与帕累托前沿** | 20 组闭环消融<br>（Spatial 11 + LIBERO-10 9） | 单块推理延迟从 **294.7 ms** 压降至 **96.2 ms（3.06×）**（`torch.compile` + `N=2` 去噪）；`INT8` 量化将显存从 **8.87 GB** 压缩至 **6.18 GB（-30.3%）** | 短时程任务会掩盖长动作块（`chunk=50`）的开环漂移风险，**长时程 `LIBERO-10` 才是加速方案的真正试金石** |
| **阶段二：微调价值与多模态 OOD** | 17 组闭环评测<br>（4 套件基线 + 9 组 OOD） | 零样本 `pi05_base` 全线 **0.0%（0/40）**，微调版 **97.5%（39/40）** 且零额外推理开销；**3,563 次语言改写 0% 掉点**，但长时程局部遮挡骤降 **-70%**（仅剩 30%） | **像素 L1 悖论**：长时程遮挡像素 L1（`0.0227`）比暗光小 **5.2×**，掉点却大 **7×**，暴露单帧马尔可夫策略缺少时序视觉记忆的架构瓶颈 |
| **阶段三：24G 微调范式横评与实训** | 9 组显存/吞吐探针 + 2 组 3,000 步全套件实训 + 80 局闭环验收 | 4.14B 全量微调 `bs=1` 即触发 **CUDA OOM**；同 24K 帧（官方 1/64 预算）下，**`VLM+Expert LoRA`（0.25% 参数）以 20.0% 闭环成功率 8 倍完胜 `Freeze VLM`（2.5%）** | **双重反直觉发现**：① 给 VLM 挂 LoRA 显存最省（`11.76 GB`），但因穿越 3B VLM 反向传播导致吞吐比冻结 VLM 慢 **24.7%**；② 未合并 PEFT 推理会带来 **+42.4%** 延迟开销，部署必须 `merge_and_unload()` |

---

## 仓库目录结构

```text
pi05_libero_benchmark/
├── README.md                                  # 项目说明、复现指南与完整图文实验分析报告
├── env.example.sh                             # 环境变量模板（需复制为 env.sh 并按本地路径修改）
├── scripts/                                   # 三阶段训练、评测、OOD 注入与高清出图脚本
│   ├── restore_gpu_env.sh                     # 容器化 GPU 环境离屏渲染与依赖一键恢复脚本
│   ├── eval_stage2_ood.py                     # 阶段一/二/三通用闭环评测与多模态 OOD 注入脚本
│   ├── train_stage3_logged.py                 # 阶段三训练指标记录与防爆盘 Checkpoint 清理钩子
│   ├── run_stage3_b2.py                       # 阶段三策略 B2 训练与断点续训 (--resume) 总控脚本
│   ├── eval_stage3_b2.py                      # 阶段三 4 套件闭环自动验收与汇总脚本
│   ├── plot_stage3_figures.py                 # 导出 fig8（24G 显存边界与吞吐扩展图）
│   ├── plot_stage3_loss.py                    # 导出 fig9（双范式训练 Loss 与墙钟收敛曲线）
│   └── plot_stage3_closed_loop.py             # 导出 fig10（4 套件闭环成功率与延迟权衡图）
├── results/                                   # 汇总实验数据（CSV / JSON）
│   ├── stage1_summary.csv
│   ├── stage2_summary.csv
│   ├── stage3_vram_summary.csv
│   ├── stage3_b2_summary_003000.csv
│   ├── stage3_b2_detail_003000.csv
│   └── libero_ood_split.json                  # 任务级 OOD 划分清单（排除 libero_10）
└── assets/
    └── figures/                               # 全套 10 张 300 DPI 高清实验图表（仅 PNG，不含 PDF）
        ├── fig1_latency_breakdown.png
        ├── fig2_spatial_vs_libero10_drop.png
        ├── fig3_vram_latency_pareto.png
        ├── fig4_base_vs_finetuned.png
        ├── fig5_stage2_ood_robustness.png
        ├── fig6_l1_vs_success_paradox.png
        ├── fig7_visual_ood_gallery.png
        ├── fig8_stage3_vram_throughput.png
        ├── fig9_stage3_loss_curves.png
        └── fig10_stage3_b2_closed_loop.png
```

---

## 一、快速上手与完整复现指南

### 1. 软硬件环境要求

- **GPU**：单卡 NVIDIA A10 24 GB（`Freeze VLM` 约需 13.92 GB，`VLM+Expert LoRA` 在 `bs=8` 下仅需 **11.76 GB**，12 GB 消费级显卡如 RTX 3060 / 4070 亦可复现 LoRA 训练与 BF16 推理）。
- **核心依赖实测版本**：
  - Python `3.12` | PyTorch `2.13.0+cu130` | CUDA `13.0`
  - `lerobot==0.7.2`（editable 安装）| `peft==0.20.0` | `bitsandbytes==0.50.2`
  - `hf-libero==0.1.6` | `robosuite==1.4.0` | `mujoco==3.3.7` | `bddl==1.0.1`
  - Linux 离屏渲染系统库：`libegl-mesa0`, `libegl1`, `libgles2`, `libosmesa6`

### 2. 环境配置与模型/数据准备

```bash
# 1. 复制环境变量模板并按本地路径修改
cp env.example.sh env.sh
source env.sh

# 2. 若在无头（Headless）Linux GPU 容器中运行，执行一键环境恢复（安装离屏渲染库与依赖）
bash scripts/restore_gpu_env.sh
```

**需要提前准备的本地资产（默认存放于 `/mnt/workspace/pi05_repro/`）：**
1. **预训练底座与微调锚点**：
   - `models/pi05_base`（通用具身底座，[lerobot/pi05_base](https://huggingface.co/lerobot/pi05_base)）
   - `models/pi05_libero_finetuned`（官方 8×H100 全量微调版，[lerobot/pi05_libero_finetuned](https://huggingface.co/lerobot/pi05_libero_finetuned)）
   - `models/paligemma_tokenizer`（PaliGemma 分词器）
2. **微调数据集**：
   - `datasets/libero`（Hugging Face 官方 `lerobot/libero` v3.0：4 套件、40 任务、1,693 条人类遥操作成功示教轨迹、273,465 帧，与 OpenPI `physical-intelligence/libero` 逐帧一致）

> **路径迁移提示**：脚本默认读取 `/mnt/workspace/pi05_repro/` 下的模型与数据集路径。若迁移至其他机器，请统一修改脚本顶部的 `BASE_MODEL`、`TOKENIZER_PATH`、`DATASET_ROOT` 与 `OUT_ROOT` 常量。

### 3. 三阶段一键复现命令

#### 阶段一：推理加速、图编译与显存压缩闭环消融

```bash
# 1. 默认 Eager BF16 基线（N=10 去噪, chunk=10）
python -u scripts/eval_stage2_ood.py \
  --policy.path=/mnt/workspace/pi05_repro/models/pi05_libero_finetuned \
  --policy.text_tokenizer_name=/mnt/workspace/pi05_repro/models/paligemma_tokenizer \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --policy.num_inference_steps=10 \
  --env.type=libero \
  --env.task=libero_spatial \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --output_dir=/mnt/workspace/pi05_repro/outputs/stage1_eager_d10

# 2. 最速帕累托前沿复现示例（BF16 + torch.compile + N=2 去噪，单块延迟 ~96.2 ms）
python -u scripts/eval_stage2_ood.py \
  --policy.path=/mnt/workspace/pi05_repro/models/pi05_libero_finetuned \
  --policy.text_tokenizer_name=/mnt/workspace/pi05_repro/models/paligemma_tokenizer \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.compile_model=true \
  --policy.n_action_steps=10 \
  --policy.num_inference_steps=2 \
  --env.type=libero \
  --env.task=libero_10 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --output_dir=/mnt/workspace/pi05_repro/outputs/stage1_compile_d2
```

#### 阶段二：4 套件基线对比与多模态 OOD 压力测试

```bash
# 运行标准闭环与 OOD 评测示例（Clean / 视觉暗光 / 高斯噪声 / 局部遮挡 / 语言改写 / 双模态复合）
# 可通过 eval_stage2_ood.py 内的 OOD 环境变量切换扰动模式，默认运行 Clean 基线
python -u scripts/eval_stage2_ood.py \
  --policy.path=/mnt/workspace/pi05_repro/models/pi05_libero_finetuned \
  --policy.text_tokenizer_name=/mnt/workspace/pi05_repro/models/paligemma_tokenizer \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.n_action_steps=10 \
  --policy.num_inference_steps=10 \
  --env.type=libero \
  --env.task=libero_spatial \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --output_dir=/mnt/workspace/pi05_repro/outputs/stage2_demo
```

#### 阶段三：策略 B2 正式微调（支持断点续训与防爆盘清理）

```bash
# 1. 组 A：VLM+Expert 全主干注意力 LoRA (r=16, alpha=32, 10.27M 参数, Peak LR=1.0e-4, ~11.76 GB)
python -u scripts/run_stage3_b2.py --paradigm=lora_all

# 2. 组 B：Freeze VLM 仅训动作专家 (693.42M 参数, Peak LR=2.5e-5, ~13.92 GB)
python -u scripts/run_stage3_b2.py --paradigm=freeze_vlm

# （若中途遇限时关机或断线，加 --resume 即可从最新断点无缝接续）
# python -u scripts/run_stage3_b2.py --paradigm=lora_all --resume
```

#### 阶段三：全 4 套件在线闭环验收与高清出图

```bash
# 对两个 3,000 步自训权重执行 LIBERO 全 4 套件（40 局/模型）MuJoCo 闭环验收
python -u scripts/eval_stage3_b2.py --ckpt=003000

# 导出阶段三全套 300 DPI 高清 PNG 图表（fig8, fig9, fig10）
python scripts/plot_stage3_figures.py
python scripts/plot_stage3_loss.py
python scripts/plot_stage3_closed_loop.py
```

---

## 二、阶段一实验分析：推理加速、显存压缩与帕累托前沿

在阶段一中，我们以官方微调版 **`pi05_libero_finetuned`** 为成熟策略靶点，在短时程 `LIBERO-Spatial`（11 组）和长时程多阶段 `LIBERO-10`（9 组）上累计完成了 **20 组在线闭环仿真消融**，系统评估了**流匹配去噪步数（`N=1/2/3/5/10`）、开环动作块长度（`chunk=10/25/50`）、`torch.compile` 图编译**与 **`bitsandbytes INT8` 权重量化**四条加速/压缩路径。

### 1. 推理延迟拆解与显存压缩核心对比表（NVIDIA A10, `chunk=10`）

| 推理配置 | 精度 / 编译 | 单块总延迟 | 相对基线加速 | VLM Prefill (3B) 占比 | Action Expert 去噪 (300M) 占比 | 推理峰值显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eager (`N=10`，默认基线)** | BF16 / Eager | **294.7 ms** | 1.00× | 36% (~106 ms) | **64%** (~189 ms) | 8.87 GB |
| Eager (`N=5`) | BF16 / Eager | 200.6 ms | 1.47× | 53% | 47% | 8.87 GB |
| Eager (`N=2`) | BF16 / Eager | 144.3 ms | 2.04× | 74% | 26% | 8.87 GB |
| `torch.compile` (`N=10`) | BF16 / Compile | 138.1 ms | 2.13× | 62% (~86 ms) | 38% (~52 ms) | 8.87 GB |
| `torch.compile` (`N=3`) | BF16 / Compile | 101.8 ms | 2.89× | 84% | 16% | 8.87 GB |
| **`torch.compile` (`N=2`，最速前沿)** | BF16 / Compile | **96.2 ms** | **3.06×** | **89%** (~86 ms) | **11%** (~10 ms) | 8.87 GB |
| **显存优先路线（`bitsandbytes INT8`）** | INT8 / 量化 | 略高于编译版 | 显存优化路线 | — | 存在反量化算子开销 | **6.18 GB (-30.3%)** |

> 完整 20 组闭环消融原始明细请参见仓库中的 [`results/stage1_summary.csv`](results/stage1_summary.csv)。

![Stage 1 Latency Breakdown: Prefill vs. Denoising](assets/figures/fig1_latency_breakdown.png)

![Stage 1 Spatial vs. LIBERO-10 Long-Horizon Ablation](assets/figures/fig2_spatial_vs_libero10_drop.png)

![Stage 1 VRAM & Latency Pareto Frontier](assets/figures/fig3_vram_latency_pareto.png)

### 2. 核心洞察

1. **线性延迟规律与系统瓶颈转移（Fig. 1）**：实测拟合出三条精确的延迟公式——`Eager Spatial` 为 $106.1 + 18.9 N\text{ ms}$，`Eager LIBERO-10` 为 $108.5 + 20.8 N\text{ ms}$，开启 `torch.compile` 后骤降至 **$86.0 + 5.2 N\text{ ms}$**（单步去噪斜率压低 3.6×）。当叠加 `Compile + N=2` 压至 **96.2 ms（3.06×）** 后，去噪仅占 11%，**3B VLM 的一次 Prefill（~86 ms，占 89%）成为绝对下界（Prefill Floor）**，继续压缩步数收益微乎其微。
2. **长时程任务是开环动作块（`chunk`）的“照妖镜”（Fig. 2）**：在短时程 `LIBERO-Spatial` 上拉长动作块（如 `chunk=50`）容易制造“提速且不掉点”的假象；但切入多阶段长时程 `LIBERO-10` 后，过长的开环执行间隔会迅速放大累积误差导致成功率陡降——证明 VLA 加速应优先选 **“图编译 + 少步去噪”**，而非盲目拉长 `chunk`。
3. **显存与速度双路线选型（Fig. 3）**：显存 $\ge 12\text{ GB}$ 时，**`BF16 + torch.compile + N=2/3`** 稳居帕累托速度前沿；若目标设备为 8 GB 边缘端显卡，**`INT8` 量化**可将峰值显存从 `8.87 GB` 压缩至 **`6.18 GB`**（释放约 30% 显存），但受反量化开销制约其延迟劣于编译版 BF16。

---

## 三、阶段二实验分析：微调价值验证与多模态 OOD 鲁棒性体检

阶段二固定标准推理配置（`BF16`, `chunk=10`, `denoise=10`），通过 **17 组完整闭环评测（B1–B4）** 回答两个部署前的核心问题：**① 通用底座能否免微调直接落地？② 微调后的策略面对真实环境视觉与语言干扰稳不稳？**

### 1. 零样本底座 vs. 领域微调：零额外推理成本换取 +97.5% 跃升

| 模型 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 | **4 套件宏均值** | 平均块延迟 | 推理峰值显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pi05_base`（零样本底座）** | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | **0.0% (0/40)** | 300.4 ms | 8.87 GB |
| **`pi05_libero_finetuned`（微调版）** | **100.0% (10/10)** | **90.0% (9/10)** | **100.0% (10/10)** | **100.0% (10/10)** | **97.5% (39/40)** | 301.6 ms | 8.87 GB |

![Stage 2 Base vs Finetuned](assets/figures/fig4_base_vs_finetuned.png)

- **为什么 `pi05_base` 全线归零？** 并非推理链路异常（延迟与显存完全一致），根因在于**具身控制接口与动作统计量失配**——通用底座默认输出 32 维填充动作并期望三路命名相机，未经 LIBERO 7 自由度相对末端控制与特定尺度对齐，机械臂无法精准闭合抓手。
- **零部署溢价**：领域微调带来的 **+97.5%** 成功率跃升，在上线推理阶段不增加任何延迟或显存开销。

### 2. 多模态 OOD 压力测试与“像素 L1 悖论”

我们在策略分词器与视觉编码器入口前实时注入了 5 类训练集从未出现过的扰动，实测结果呈现高度非对称的鲁棒性阶梯：

| 评测套件 | 扰动类型 | 实测成功率 | 相对 Clean 掉点 | 像素均值 L1 / 语言改写次数 | 鲁棒性分级 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `LIBERO-Spatial` | Clean 基线 | 100.0% (10/10) | — | 0.0 | 基线 |
| `LIBERO-Spatial` | 语言同义改写 (`lang_para`) | **100.0% (10/10)** | **0.0%** | 同义改写实时注入 | 免疫 |
| `LIBERO-Spatial` | 高斯传感器噪声 (`vis_noise`) | **100.0% (10/10)** | **0.0%** | 全局均匀噪声 | 免疫 |
| `LIBERO-Spatial` | 暗光与暖色偏 (`vis_light`) | **100.0% (10/10)** | **0.0%** | **L1 = 0.235**（全场最大） | 免疫 |
| `LIBERO-Spatial` | 固定局部遮挡 (`vis_occlude`) | 90.0% (9/10) | -10.0% | 局部黑块遮挡 | 轻度退化 |
| `LIBERO-Spatial` | 双模态复合扰动 (`vis_lang`) | 80.0% (8/10) | **-20.0%** | 视觉+语言轻度叠加 | 中度退化（超线性） |
| `LIBERO-10` | Clean 基线 | 100.0% (10/10) | — | 0.0 | 基线 |
| `LIBERO-10` | 语言同义改写 (`lang_para`) | **100.0% (10/10)** | **0.0%** | 两套件累计 **3,563 次**改写 | 免疫 |
| `LIBERO-10` | 高斯传感器噪声 (`vis_noise`) | **100.0% (10/10)** | **0.0%** | 全局均匀噪声 | 免疫 |
| `LIBERO-10` | 暗光与暖色偏 (`vis_light`) | 90.0% (9/10) | -10.0% | **L1 = 0.117** | 轻度退化 |
| `LIBERO-10` | **固定局部遮挡 (`vis_occlude`)** | **30.0% (3/10)** | **-70.0%** | **L1 = 0.0227** | **断崖失效** |

![Stage 2 Multimodal OOD Robustness](assets/figures/fig5_stage2_ood_robustness.png)

![Stage 2 Pixel L1 Paradox](assets/figures/fig6_l1_vs_success_paradox.png)

![Stage 2 Visual OOD Gallery](assets/figures/fig7_visual_ood_gallery.png)

- **语义泛化极其稳健**：两套基准共执行 **3,563 次实时指令同义改写**（如 `moka pot` $\rightarrow$ `espresso maker`、`black bowl` $\rightarrow$ `dark cereal bowl`），最终 **20/20 零掉点**，证明微调后的 3B PaliGemma 大脑未发生语言死记硬背。
- **核心科研发现——像素 L1 悖论（Fig. 6）**：传统直觉认为画面像素变动越大策略越容易失效，但实测截然相反——`LIBERO-10` 局部遮挡的平均像素 L1 仅为 **`0.0227`**，比同套件暗光色偏（`0.117`）**小 5.2 倍**，成功率掉点却**放大了 7 倍（-70% vs. -10%）**。
- **底层机理归因**：SigLIP 预训练主干对全局亮度/色调/噪声天然具备表观不变性；但当前 $\pi_{0.5}$ 属于**单帧无记忆马尔可夫策略**（`n_obs_steps=1, use_visual_memory=False`），在长时程多阶段任务中一旦工作区关键目标被固定遮挡，策略无法回溯历史帧定位物体，从而陷入阶段性卡死。
- **真实输入实证（Fig. 7）**：由于仿真器录制的 `.mp4` 为 MuJoCo 干净画面，我们在 `preprocessor` 分词入口前直接截帧落盘构建了多视角视觉 OOD 图集，确保扰动 100% 生效并直观呈现工作区遮挡位置。

---

## 四、阶段三实验分析：24G 单卡微调范式横评与实训闭环验证

承接阶段二“必须微调”的结论，阶段三围绕**单张 24 GB NVIDIA A10 GPU** 展开了前后两程系统评测：前半程通过 **9 组显存与吞吐探针** 划清四档微调范式的硬件边界；后半程通过 **策略 B2**，在完整 4 套件 LIBERO 数据集（40 任务、1,693 轨迹、273,465 帧）上从 `pi05_base` 实训 **`VLM+Expert LoRA`** 与 **`Freeze VLM`** 各 **3,000 步（`bs=8`，24,000 帧）**，并完成 80 局在线闭环验收。

### 1. 前半程：24G A10 九组显存与吞吐摸底矩阵

| 实验编号 | 微调范式 | 冻结 / 解冻范围 | 可训练参数（占比） | Batch Size | 状态 | 峰值显存 | 稳态步时 | 稳态吞吐 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `P3` | Expert-LoRA 默认 ($r=16$) | 冻死 3B VLM；仅动作专家 `q/v` 与动作头挂 LoRA | 1.35M (0.033%) | 1 | OK | 9.07 GB | 0.437 s | 2.288 smp/s |
| `P4` | Expert-LoRA 默认 ($r=16$) | 同上 | 1.35M (0.033%) | 4 | OK | 10.07 GB | 1.491 s | **2.683 smp/s** |
| `P6` | VLM+Expert LoRA ($r=16, \alpha=32$) | 原权重全冻；SigLIP + Gemma-2B + 动作专家全 `q/k/v/o` 及动作头挂 LoRA | 10.27M (0.247%) | 1 | OK | 9.22 GB | 0.815 s | 1.227 smp/s |
| `P7` | VLM+Expert LoRA ($r=16, \alpha=32$) | 同上 | 10.27M (0.247%) | 4 | OK | 10.30 GB | 2.019 s | 1.981 smp/s |
| `P9` | VLM+Expert LoRA ($r=16, \alpha=32$) | 同上 | 10.27M (0.247%) | **8** | OK | **11.76 GB** | 3.978 s | 2.011 smp/s |
| `P1` | Freeze VLM (Expert Only) | 冻死 3.45B VLM；全量解冻 693M 动作专家与动作头 | 693.42M (16.74%) | 1 | OK | 12.82 GB | 0.488 s | 2.049 smp/s |
| `P2` | Freeze VLM (Expert Only) | 同上 | 693.42M (16.74%) | 4 | OK | 12.83 GB | 1.543 s | 2.592 smp/s |
| `P8` | Freeze VLM (Expert Only) | 同上 | 693.42M (16.74%) | **8** | OK | 13.92 GB | **2.995 s** | **2.671 smp/s** |
| `P5` | Full Fine-Tuning (4.14B) | 全主干 100% 参数解冻 | 4,143.4M (100.0%) | 1 | **OOM** | **21.68 GB** | — | — |

![Stage 3 24G VRAM Boundary and Throughput](assets/figures/fig8_stage3_vram_throughput.png)

- **四档硬件门槛清晰划定**：4.14B 全量微调在 `bs=1` 分配至 `21.68 GB` 即突破 A10 22.30 GiB 可用上限触发 **CUDA OOM**；`Freeze VLM` 需 16–24 GB 显卡（`bs=8` 占 `13.92 GB`）；而两档 LoRA 全线压在 **12 GB 消费级显卡红线以下**（`VLM+Expert LoRA` 开至 `bs=8` 仅需 `11.76 GB`）。
- **反直觉算力发现——3B VLM 反向传播代价**：同样 `bs=8` 下，仅训 10.27M 参数的 `VLM+Expert LoRA` 吞吐（`2.011 smp/s`）比可训练参数多出 **67.5 倍**的 `Freeze VLM`（`2.671 smp/s`）**慢了 24.7%**。原因在于 `Freeze VLM` 在小脑边界截断了计算图，3B VLM 仅做无梯度前向；而给 VLM 挂上 LoRA 后，反向传播必须贯穿整个 3B VLM 并触发梯度检查点激活重计算（Activation Recomputation）。
- **A10 算力饱和拐点**：从 `bs=4` 增至 `bs=8`，两类范式吞吐增幅仅剩 `+1.5%–3.0%`，证明 `bs=8` 已将 A10 Tensor Core 基本吃满。

### 2. 后半程：策略 B2 算力规模对比、训练收敛与 80 局闭环验收

#### (a) 训练规模与数据预算对照：策略 B2（24G 单卡） vs. 官方 8×H100

| 对比维度 | 我们的策略 B2（`VLM+Expert LoRA` / `Freeze VLM`） | 官方全量微调（`pi05_libero_finetuned`） | 规模比例 |
| :--- | :---: | :---: | :---: |
| **底层训练数据集** | `lerobot/libero`（40 任务 / 1,693 轨迹 / 273,465 帧） | `lerobot/libero`（完全同源同帧） | **1:1 同口径** |
| **硬件规格** | 单张 **NVIDIA A10 (24 GB)** | **8× H100 (80 GB)** | 单卡入门 vs. 集群 |
| **全局 Batch Size** | **8**（单卡 8 × 梯度累积 1） | **256**（单卡 32 × 8 卡） | 1 / 32 |
| **优化步数** | **3,000 步** | **6,000 步** | 1 / 2 |
| **累计见过帧数（`bs × steps`）** | **24,000 帧（24K）** | **1,536,000 帧（1.54M）** | **1 / 64** |
| **完整 Epoch 数（`帧数 / 273,465`）** | **~0.09 Epoch**（平均 ~600 帧/任务） | **~5.6 Epochs** | **1 / 64** |

#### (b) 双范式训练收敛动态与工程开销对比（同 24K 帧预算）

| 指标 | `S3_freeze_vlm_full4`（冻结 VLM） | `S3_lora_all_full4`（VLM+Expert LoRA） | 优胜对比 |
| :--- | :---: | :---: | :--- |
| **可训练参数** | 693.42M (16.74%) | **10.27M (0.25%)** | LoRA 参数小 **67.5×** |
| **学习率策略** | $2.5\times 10^{-5} \rightarrow 2.5\times 10^{-6}$（Cosine, Warmup 200） | $1.0\times 10^{-4} \rightarrow 1.0\times 10^{-5}$（Cosine, Warmup 200） | LoRA 适配高学习率 |
| **Loss 演进（step 50 $\rightarrow$ 1500 $\rightarrow$ 3000）** | `0.4584` $\rightarrow$ `0.2509` $\rightarrow$ `0.2017` | **`0.4292` $\rightarrow$ `0.2216` $\rightarrow$ `0.1834`** | **LoRA 全程更低** |
| **末 10 条均 Loss / 平均梯度范数** | `0.2132` / `1.148` | **`0.1822` / `0.511`** | LoRA 收敛更深、更平稳 |
| **训练显存 / 平均步时 / 总耗时** | 13.92 GB / **3.007 s** / **~2.5 h** | **11.76 GB** / 4.054 s / ~3.4 h | 显存 LoRA 胜，单步速度 Freeze VLM 胜 |
| **磁盘 Checkpoint 总占用** | 20 GB | **223 MB** | **LoRA 体积小 ~90×** |

![Stage 3 Training Loss Curves](assets/figures/fig9_stage3_loss_curves.png)

> **墙钟时间反超（Fig. 9c）**：尽管 `VLM+Expert LoRA` 单步慢 25%，但凭借更高效的跨模态特征适应，从约 **125 分钟**起在墙钟时间维度也实现了对 `Freeze VLM` 的 Loss 反超。

#### (c) LIBERO 4 套件（40 局/模型）在线闭环实测成绩单

| 模型 / 微调范式 | 训练预算（帧数） | Spatial | Object | Goal | LIBERO-10 | **4 套件宏均值** | 推理延迟 | 推理显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pi05_base`**（零样本下界锚点） | 0 | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) | **0.0% (0/40)** | 300.4 ms | 8.87 GB |
| **`Freeze VLM`**（24G 实训 3K 步） | 24K (0.09 ep) | 0.0% (0/10) | 0.0% (0/10) | 10.0% (1/10) | 0.0% (0/10) | **2.5% (1/40)** | 313.0 ms | 8.87 GB |
| **`VLM+Expert LoRA`**（24G 实训 3K 步） | 24K (0.09 ep) | **30.0% (3/10)** | **30.0% (3/10)** | 0.0% (0/10) | **20.0% (2/10)** | **20.0% (8/40)** | 429.6 ms* | 8.91 GB |
| **`pi05_libero_finetuned`**（官方全量上限参考） | 1.54M (5.6 ep, 64×) | 100.0% (10/10) | 90.0% (9/10) | 100.0% (10/10) | 100.0% (10/10) | **97.5% (39/40)** | 301.6 ms | 8.87 GB |

> `*` 注：`429.6 ms`（23.3 Hz）为 `LeRobot` 默认以**未合并 PEFT 旁路（Unmerged Adapter）**直接推理的实测延迟，比稠密基线（`301.6 ms`）多出 **+42.4%** 算子开销；上线前调用 `merge_and_unload()` 折叠回主干权重即可彻底消除该额外延迟。

![Stage 3 Closed-Loop Benchmark](assets/figures/fig10_stage3_b2_closed_loop.png)

### 3. 核心结论与工程落地建议

1. **0.25% 参数打出 8 倍闭环成功率**：在极低样本预算（官方 1/64 算力）下，`VLM+Expert LoRA` 在 3 个套件率先破冰（包括 **2 局高难度长时程 `LIBERO-10`**），以 **20.0% vs. 2.5%** 完胜 `Freeze VLM`。这证实**在跨域微调 VLA 时，完全锁死 3B VLM 大脑是严重的性能瓶颈**；即便只为视觉与语言注意力层注入轻量低秩补丁，也能大幅加速桌面视角与动作专家的跨模态对齐。
2. **套件难度分层**：`Spatial`（30%）与 `Object`（30%）在每任务仅见过 ~600 帧时即可涌现成功抓取；而场景物体高度重合、高度依赖细粒度目标语义区分的 `LIBERO-Goal`（0%）需要更长训练步数才能充分收敛。
3. **部署必避陷阱——未合并 PEFT 延迟开销（Fig. 10b）**：`LeRobot` 默认评测加载未合并的 PEFT 旁路适配器（Unmerged Adapter），导致 `VLM+Expert LoRA` 推理延迟从基准 `301.6 ms` 飙升至 **`429.6 ms`（+42.4%）**。实际部署前务必调用 `model.merge_and_unload()` 将低秩矩阵折叠回主干权重，即可实现零额外延迟开销（回归 ~300 ms）。

---

## 五、致谢与参考文献（Acknowledgments & Citations）

本研究的实验基准、代码实现与预训练权重高度依赖以下卓越的开源项目与学术工作，谨此致谢：

- **$\pi_{0.5}$ & $\pi_0$ / OpenPI（Physical Intelligence）**：感谢 Physical Intelligence 团队开源的 [OpenPI](https://github.com/Physical-Intelligence/openpi) 架构与预训练权重，为通用视觉-语言-动作（VLA）流匹配策略奠定了基础。
- **LeRobot（Hugging Face）**：感谢 Hugging Face 团队维护的 [LeRobot](https://github.com/huggingface/lerobot) 框架（v0.7.2），提供了高质量的 $\pi_{0.5}$ PyTorch 移植、PEFT LoRA 集成以及 v3.0 视频压缩版 `lerobot/libero` 数据集。
- **LIBERO（UT Austin）**：感谢 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 基准提供的多套件终身机器人操作 MuJoCo 物理仿真考场与人类示教数据。

### BibTeX 引用

```bibtex
@article{intelligence2025pi05,
  title={$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization},
  author={Physical Intelligence and Black, Kevin and Brown, Noah and Darpinian, James and Dhabalia, Karan and Driess, Danny and Esmail, Adnan and Equi, Michael and Finn, Chelsea and Fusai, Niccolo and Galliker, Manuel Y. and Ghosh, Dibya and Groom, Lachy and Hausman, Karol and Ichter, Brian and Jakubczak, Szymon and Jones, Tim and Ke, Liyiming and LeBlanc, Devin and Levine, Sergey and Li-Bell, Adrian and Mothukuri, Mohith and Nair, Suraj and Pertsch, Karl and Ren, Allen Z. and Shi, Lucy Xiaoyang and Smith, Laura and Springenberg, Jost Tobias and Stachowicz, Kyle and Tanner, James and Vuong, Quan and Walke, Homer and Walling, Anna and Wang, Haohuan and Yu, Lili and Zhilinsky, Ury},
  journal={arXiv preprint arXiv:2504.16054},
  year={2025}
}

@article{black2024pi0,
  title={$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control},
  author={Black, Kevin and Brown, Noah and Driess, Danny and Esmail, Adnan and Equi, Michael and Finn, Chelsea and Fusai, Niccolo and Groom, Lachy and Hausman, Karol and Ichter, Brian and Jakubczak, Szymon and Jones, Tim and Ke, Liyiming and Levine, Sergey and Li-Bell, Adrian and Mothukuri, Mohith and Nair, Suraj and Pertsch, Karl and Shi, Lucy Xiaoyang and Tanner, James and Vuong, Quan and Walling, Anna and Wang, Haohuan and Zhilinsky, Ury},
  journal={arXiv preprint arXiv:2410.24164},
  year={2024}
}

@misc{cadene2024lerobot,
  author={Cadene, Remi and Alibert, Simon and Soare, Alexander and Gallouedec, Quentin and Zouitine, Adil and Palma, Steven and Kooijmans, Pepijn and Aractingi, Michel and Shukor, Mustafa and Aubakirova, Dana and Russi, Martino and Capuano, Francesco and Pascal, Caroline and Choghari, Jade and Moss, Jess and Wolf, Thomas},
  title={LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch},
  howpublished={\url{[https://github.com/huggingface/lerobot](https://github.com/huggingface/lerobot)}},
  year={2024}
}

@inproceedings{liu2023libero,
  title={LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning},
  author={Liu, Bo and Zhu, Yifeng and Gao, Chongkai and Feng, Yihao and Liu, Qiang and Zhu, Yuke and Stone, Peter},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2023}
}
```
