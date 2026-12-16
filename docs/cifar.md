# CIFAR 单卡对照实验

数据按 ImageFolder 组织，训练集和验证集的类别目录名需一致。例如 CIFAR-100 使用 `data/cifar100_imagefolder/{train,val}/<类别>/`，CIFAR-10 使用 `data/cifar10_imagefolder/{train,val}/<类别>/`。

在仓库根目录预览一组命令。预览会检查数据路径和类别数，不创建文件或启动训练。

```bash
python run_cifar.py --data-root ./data --cifar 100 --method inside --seed 0 \
  --output runs/c100-inside-s0
```

确认后在命令末尾加 `--execute`。每组使用新目录，已有路径会被拒绝。默认选择 `--gpu 0`，单卡 DDP 使用本机端口 `--port 30310`。

- 脚本默认选择 `--method inside`。需要原版对照时，固定数据集和种子，改用 `--method baseline` 并指定另一个输出目录。原实验在两套数据上各用种子 0、1、2。
- 默认预训练使用 ResNet-18、32×32 输入、MoCo v2 增强、单向对比、单层投影、batch 256、K=4096、T=0.2、m=0.99。学习率从 0.1 余弦衰减。加权组从第 31 轮开始切换损失。
- `pretrain/` 保存第 30、50、100、150、200 轮权重。仅用 `checkpoint_0199.pth.tar` 冻结编码器，训练线性分类器 100 轮。每个阶段的命令与日志分别保存在 `config.json` 和 `run.log`。比较 `linear_200/run.log` 最后一次验证的 Acc@1。

## 矩阵版的两层 MLP 和双向对比

以下命令预览 CIFAR-100 seed 0 的 Inside 实验。将 `./data` 换成实际数据根目录，确认后追加 `--execute` 启动。若需同结构对照，将 `--method inside` 改为 `--method baseline`，保留两个开关并更换输出目录。

```bash
python run_cifar.py --data-root ./data --cifar 100 --seed 0 \
  --method inside --mlp --symmetric --output runs/c100-inside-mlp-sym-s0
```

| 开关 | 投影 | 对比方向 |
| --- | --- | --- |
| 均省略 | 单层线性 | A→B |
| `--mlp` | 两层 MLP | A→B |
| `--symmetric` | 单层线性 | A→B、B→A |
| `--mlp --symmetric` | 两层 MLP | A→B、B→A |

- 在 ResNet-18 上，query 和 key 编码器的投影层均为 Linear(512, 512) → ReLU → Linear(512, 128)。query 通过反向传播学习，key 通过动量更新。冻结线评时丢弃整个投影层。
- 双向模式将两个视图按相反顺序拼接。每批 256 张图对应 512 行 logits，共享同一份旧队列，每步更新一次动量编码器并入队 512 个 key。K=4096 时队列每 8 步轮换一遍。此模式会增加计算量和显存用量。
- 选 Inside 时，前 30 轮仍是普通交叉熵，第 31 轮开始对两个方向应用内部加权并按有效行平均。两个结构开关从首轮就生效。不引入转移矩阵或 Prototype 筛选。
- 新 checkpoint 与逐轮指标记录 `mlp` 和 `symmetric`。断点续训需要保持这两个设置一致。与历史矩阵实验比较时要注意损失、初始化和随机种子处理的差异。

## 追加第 30、100 轮线评

等对应实验的第 200 轮线评结束，执行以下预览，确认后加 `--execute`。输入为单个实验的输出目录。脚本不调用预训练入口。

```bash
python probe_cifar.py --run runs/c100-inside-mlp-sym-s0
```

复用 `linear_200/config.json` 里的数据、种子、GPU、端口与线评参数，读取 `pretrain/checkpoint_0029.pth.tar` 和 `pretrain/checkpoint_0099.pth.tar`。每个节点单独训练冻结骨干的线性分类器 100 轮，写入 `linear_030` 和 `linear_100`。已存在的输出不会覆盖。只补一个节点时可用 `--nodes 30` 或 `--nodes 100`。

比较各节点第 100 次验证的 Acc@1。第 30 轮是两种损失尚未分开的对照点。第 100 轮可观察中期差异，第 200 轮用于比较最终结果。比较收敛用时要在同一机器上按种子配对，并从预训练指标累计耗时。
