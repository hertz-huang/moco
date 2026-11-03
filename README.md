# Portable CIFAR MoCo pipeline

来自 323 上 `rsa_strong_beta0_v1/prepared_source` 的实际实验源码快照，包含训练与线性评估子进程的随机种子修复。训练算法保持该快照原样；运行入口改为独立目录和参数化配置。仓库不包含历史结果、日志、数据集或模型权重，也不依赖旧实验目录。

## 在新设备准备

Linux、Bash 4+、Python 3.10、NVIDIA GPU。依赖锁定为 323 的 PyTorch 2.4.1+cu121、torchvision 0.19.1+cu121 等实际版本；不要求系统另装 CUDA toolkit。

在 3w45 只在 `/home/lihe0288/huangzheng` 下克隆本分支。进入克隆目录后：

```bash
PYTHON_BOOTSTRAP=/home/lihe0288/huangzheng/conda-env/bin/python bash setup.sh
bash run.sh --dry-run
```

`.venv`、`.runtime`、缓存和临时文件都在克隆目录内。不修改 shell 启动文件、全局 Conda、系统 Python 或 Git 配置。`ROOT` 和 `DATA_ROOT` 覆盖路径也必须在克隆目录内；拒绝经符号链接指向目录外的路径。上述约束由标准入口提供，不是任意第三方代码的操作系统级沙箱。

## 数据与运行

数据另行准备，不在本次迁移中传输。需要 ImageFolder 结构：

```text
data/cifar10_imagefolder/{train,val}/<class>/*.png
data/cifar100_imagefolder/{train,val}/<class>/*.png
```

沿用 323 的评估约定：`val` 是 CIFAR 官方 test。该分数不能同时用于调参和作为独立测试结论。

```bash
# 先检查命令和所有路径；不会启动 Python 或创建运行目录
bash run.sh --dry-run
# 有数据和环境后，小规模验证；2 轮预训练 + 1 轮线性评估
EXPERIMENT_NAME=smoke_v1 DATASETS=cifar10 bash run.sh --smoke
# 正式实验需主动执行；默认 200 轮预训练 + 100 轮线性评估
EXPERIMENT_NAME=seed1_v1 SEEDS=1 GPU=0 bash run.sh
# warmup 扫描；每个 warmup 自带同机 baseline，避免依赖历史结果
EXPERIMENT_NAME=warmup_v1 WARMUPS="10 30 50 100 150 180 200" bash run.sh
```

默认两个数据集，ResNet-18、batch size 256、workers 4、seed 0、RSA strong 双视图、beta 0，CIFAR-10 alpha 0.10 / CIFAR-100 alpha 0.30。可用 `DATASETS`、`SEEDS`、`GPU`、`PORT`、`WARMUPS`、`BATCH_SIZE`、`WORKERS`、`PRETRAIN_EPOCHS`、`LINEAR_EPOCHS` 覆盖。所有任务串行；并行任务必须使用不同端口和实验名称。

新输出位于 `runs/`，包含源码快照、配置、阶段日志、最终权重、每轮指标、README 和 CSV。相同名称及配置会复用已完成阶段；代码改变后必须换实验名称。中断的预训练仍从头运行，不自动恢复。

不自动下载数据、不启动后台训练、不发送通知。不同 GPU/软件环境不保证数值轨迹逐位一致；比较应使用新设备自己的 baseline。beta=0 的修正损失在 clamp 不生效时与 InfoNCE 只差常数，准确率差异不能直接解释为噪声校正收益。
