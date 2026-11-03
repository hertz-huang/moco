#!/usr/bin/env python3
"""Generate a per-run README from config, epoch metrics and successful stage logs."""
import argparse
import json
import re
import shlex
from pathlib import Path


def read_config(path):
    config = {}
    for line in path.read_text().splitlines():
        if line.startswith('declare '):
            parts = shlex.split(line)
            if len(parts) != 3 or parts[1] == '-A':
                continue
            key, value = parts[2].split('=', 1)
        elif '=' in line:
            key, value = line.split('=', 1)
        else:
            continue
        config[key] = value
    return config


def build_readme(directory):
    config = read_config(directory / 'config.txt')
    pre = (directory / 'pretrain.log').read_text() if (directory / 'pretrain.log').exists() else ''
    linear = (directory / 'linear_eval.log').read_text() if (directory / 'linear_eval.log').exists() else ''
    metrics_file = directory / 'epoch_metrics.jsonl'
    metrics = [json.loads(line) for line in metrics_file.read_text().splitlines() if line] if metrics_file.exists() else []
    used = [row for row in metrics if row.get('corrected')]
    estimated = [row for row in metrics if 'estimated_alpha' in row]
    scores = re.findall(r'\* Acc@1\s+([\d.]+)\s+Acc@5\s+([\d.]+)', linear)
    completed = (directory / 'eval_complete.flag').exists()
    lines = [f"# {config.get('dataset', directory.name)} / {config.get('method', '未知')} / seed {config.get('seed', '?')}", '',
             f"状态：{'线性评估已完成' if completed else '未完成'}。以下数值均来自本实验文件，不填补缺失结果。", '',
             '## 实验设置', '', '| 参数 | 值 |', '|---|---|']
    for key in ('dataset', 'method', 'seed', 'alpha', 'beta', 'warmup', 'BACKBONE', 'PRETRAIN_EPOCHS', 'LINEAR_EPOCHS', 'BATCH_SIZE', 'PRETRAIN_LR', 'PRETRAIN_WD', 'LINEAR_LR', 'LINEAR_WD', 'MOCO_DIM', 'MOCO_K', 'MOCO_M', 'MOCO_T', 'TM_THRESHOLD', 'TM_EMA', 'AUG_PLUS', 'MLP', 'COSINE'):
        lines.append(f'| {key} | {config.get(key, "未记录")} |')
    lines += ['', '逐数据集路径、尺寸、归一化及 stem 的完整配置见 [config.txt](config.txt)；精确执行命令见两个阶段日志的 COMMAND 行。', '',
              '## 分类准确率', '']
    if config.get('AUGMENTATION') == 'rsa-strong':
        lines[lines.index('## 分类准确率'):lines.index('## 分类准确率')] = [
            '## 预训练增强：RSA strong', '',
            '同一图片独立增强两次，仍为MoCo双视图；不是RSA四视图训练。',
            'RandomResizedCrop面积0.2–1.0，水平翻转p=0.5；',
            'ColorJitter(0.4,0.4,0.4,0.1)以p=0.8应用，灰度p=0.2；',
            'PIL高斯模糊radius均匀取[0.1,2.0]，应用概率0.5。',
            '输入尺寸和归一化沿用当前数据集配置；线性评估增强不随本选项改变。', '',
        ]
        if config.get('method') != 'baseline' and float(config.get('beta', 'nan')) == 0:
            lines += ['beta=0：当前修正损失在clamp未生效时等于InfoNCE减去log(1-alpha)，'
                      '只相差常数；不能将alpha解释为已测得的实际增强语义噪声率。', '']
    if scores:
        final = scores[-1]
        best = max(scores, key=lambda pair: float(pair[0]))
        lines += [f'- 最后评估 epoch：Acc@1 **{final[0]}%**，Acc@5 **{final[1]}%**。',
                  f'- 最佳验证 Acc@1：**{best[0]}%**；同次验证 Acc@5：{best[1]}%。',
                  '- 来源：[linear_eval.log](linear_eval.log) 中每次验证的 `* Acc@1 … Acc@5 …` 行。',
                  '- 最佳结果是在验证/测试集上逐 epoch 比较得到的，最终结果与最佳结果分别报告。']
    else:
        lines.append('未找到线性评估准确率。')
    if metrics:
        last = metrics[-1]
        lines += [f'- 最后预训练 epoch 平均 Loss：{last["loss"]:.6f}；对比任务 Acc@1：{last["contrast_acc1"]:.4f}%，Acc@5：{last["contrast_acc5"]:.4f}%。',
                  '- 预训练准确率是队列中的对比任务准确率，不是数据集分类准确率。']
    lines += ['', '## 开始与结束的 a / b', '', 'a=alpha（正翻负），b=beta（负翻正）；矩阵为 `[[1-b,b],[a,1-a]]`。', '']
    if config.get('method') == 'baseline':
        lines.append('baseline 不使用修正矩阵，a/b 不适用；日志显示的零值不表示估计噪声率为零。')
    elif used:
        for label, row in [('第一次实际修正', used[0]), ('最后一次实际修正', used[-1])]:
            a, b = row['used_alpha'], row['used_beta']
            lines.append(f'- {label}（epoch {row["epoch"]}）：a={a:.8f}，b={b:.8f}；T=[[{1-b:.8f},{b:.8f}],[{a:.8f},{1-a:.8f}]]。')
    else:
        lines.append('未记录实际用于修正的 a/b（可能尚未结束预训练或未到 warmup 结束）。')
    if estimated:
        for label, row in [('第一次 epoch 末估计', estimated[0]), ('最后一次 epoch 末估计', estimated[-1])]:
            lines.append(f'- {label}（epoch {row["epoch"]}）：a={row["estimated_alpha"]:.8f}，b={row["estimated_beta"]:.8f}。')
        lines.append('- epoch 末估计用于下一轮；最后更新的矩阵与最后一轮实际使用的矩阵可能不同。')
    lines += ['- 来源：[epoch_metrics.jsonl](epoch_metrics.jsonl) 的 used_alpha/used_beta、estimated_alpha/estimated_beta；没有记录时不推测。', '', '## 阶段时间', '', '| 阶段 | 开始 | 结束 | 耗时（秒） |', '|---|---|---|---|']
    for label, log in [('预训练', pre), ('线性评估', linear)]:
        def field(name):
            result = re.findall(r'^' + name + r' (.+)$', log, re.M)
            return result[-1] if result else '未记录'
        lines.append(f'| {label} | {field("STAGE_START")} | {field("STAGE_END")} | {field("STAGE_SECONDS")} |')
    lines += ['', '时间来自阶段日志的 STAGE_START、STAGE_END、STAGE_SECONDS；包含该进程启动和保存 checkpoint 的耗时。', '', '## 从哪里获取信息', '',
              '| 文件 | 信息 |', '|---|---|',
              '| [config.txt](config.txt) | 本组参数、数据路径、输入尺寸、归一化、模型模式 |',
              '| [pretrain.log](pretrain.log) | 预训练命令、耗时、batch Loss/Time/Alpha/Beta、动态估计日志 |',
              '| [epoch_metrics.jsonl](epoch_metrics.jsonl) | 每轮平均 Loss、对比准确率、训练耗时、实际使用及更新后的 a/b |',
              '| [linear_eval.log](linear_eval.log) | 评估命令、耗时、训练和验证分类准确率 |',
              '| checkpoint_*.pth.tar | 预训练模型及优化器；动态模式另含 tm_state |',
              '| linear_eval/checkpoint.pth.tar | 最后一轮线性分类模型及 best_acc1 |',
              '| linear_eval/model_best.pth.tar | 验证 Acc@1 最佳时的分类模型 |',
              '| source/experiment_script.sh、source/*.py、source/moco/ | 首次运行保存的脚本与训练代码 |',
              '| ../results.csv、../summary.csv | 同数据集各组最终准确率及跨 seed 汇总；单 seed 标准差 NA |',
              '| eval_complete.flag | 线性评估成功结束标记 |', '',
              '日志链接指向最近一次成功阶段的带时间戳日志；保留的更早日志不参与本报告。', '']
    (directory / 'README.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    build_readme(parser.parse_args().directory)
