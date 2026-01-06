# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import math
import sys
import os
import matplotlib.pyplot as plt
import numpy as np
from typing import Iterable, Optional
from sklearn.metrics import roc_curve
from sklearn.preprocessing import label_binarize

import torch

from timm.data import Mixup
from timm.utils import accuracy

import util.misc as misc
import util.lr_sched as lr_sched
from sklearn.metrics import roc_curve
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')  # 忽略 sklearn 中关于 auc/f1 的 warnings
from sklearn.exceptions import UndefinedMetricWarning
warnings.simplefilter("ignore", UndefinedMetricWarning)
from sklearn.metrics import recall_score, average_precision_score, precision_recall_curve, auc


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    mixup_fn: Optional[Mixup] = None, log_writer=None,
                    args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 50

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (batchdatas, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        images       = batchdatas["image"]          # [B, 3, H, W]
        mask_inputs  = batchdatas["mask_inputs"]    # [B, 1, 256, 256]
        orig_sizes   = batchdatas["original_size"]  # list[(H_orig, W_orig)]
        
        # 把需要上 GPU 的 tensor 都 .to(device)
        images      = images.to(device, non_blocking=True)
        mask_inputs = mask_inputs.to(device, non_blocking=True)

        targets = targets.to(device, non_blocking=True)
        
        B = images.shape[0]
        batched_input = []
        for i in range(B):
            # 每张图一个 dict
            batched_input.append(
                {
                    "image": images[i],                               # [3, H, W]
                    "original_size": tuple(orig_sizes[i].tolist()),   # (H_orig, W_orig)
                    # 每张图上有 1 个 mask_input : [1, 1, 256, 256]
                    "mask_inputs": mask_inputs[i].unsqueeze(0),       # [1, 1, 256, 256]
                }
            )
        with torch.cuda.amp.autocast():
            output_dict = model(batched_input, multimask_output=False)

            class_logits = torch.cat(
                [out["class_logits"] for out in output_dict],
                dim=0
            )
            loss = criterion(class_logits, targets)

            # print(class_logits)

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, args):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Val:'

    # switch to evaluation mode
    model.eval()

    cm = np.zeros((args.nb_classes, args.nb_classes))
    outputs = torch.empty(0)
    targets = torch.empty(0)

    for batch in metric_logger.log_every(data_loader, 50, header):
        batchdatas = batch[0]
        label = batch[1]
        images       = batchdatas["image"]          # [B, 3, H, W]
        mask_inputs  = batchdatas["mask_inputs"]    # [B, 1, 1, 256, 256]
        orig_sizes   = batchdatas["original_size"]  # list[(H_orig, W_orig)]
        print(images.shape, mask_inputs.shape)
        # 把需要上 GPU 的 tensor 都 .to(device)
        images      = images.to(device, non_blocking=True)
        mask_inputs = mask_inputs.to(device, non_blocking=True)

        label = label.to(device, non_blocking=True)
        
        B = images.shape[0]
        batched_input = []
        for i in range(B):
            # 每张图一个 dict
            batched_input.append(
                {
                    "image": images[i],                               # [3, H, W]
                    "original_size": tuple(orig_sizes[i].tolist()),   # (H_orig, W_orig)
                    # 每张图上有 1 个 mask_input : [1, 1, 256, 256]
                    "mask_inputs": mask_inputs[i].unsqueeze(0),       # [1, 1, 256, 256]
                }
            )

        # compute output
        with torch.cuda.amp.autocast():
            output_dict = model(batched_input, multimask_output=False)
            output = torch.cat(
                [out["class_logits"] for out in output_dict],
                dim=0
            )

            outputs = torch.cat((outputs, torch.softmax(output, dim=1).cpu()), dim=0)
            targets = torch.cat((targets, label.cpu()), dim=0)
            predict = torch.max(output, 1)[1]
            # print(output.shape, outputs.shape, targets.shape, predict.shape)  # torch.Size([1, 2]) torch.Size([160, 2]) torch.Size([160]) torch.Size([1])

            for i in range(len(label)):  # 这个长度是指 batchsize
                cm[label[i].item()][predict[i].item()] += 1

            # 总损失（tensor,参与反传）
            loss = criterion(output, label)

        acc1, acc5 = accuracy(output, label, topk=(1, 5))

        batch_size = label.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))
    
    # np.save(os.path.join(args.output_dir, 'outputs.npy'), outputs.numpy())
    # np.save(os.path.join(args.output_dir, 'targets.npy'), targets.numpy())
    
    # 计算 AUC (多分类 AUC)/或者 2 分类的 AUC
    all_targets = targets.cpu().numpy()
    all_probability = outputs.cpu().numpy()
    unique_classes = np.unique(all_targets)
    all_targets_bin = label_binarize(all_targets, classes=list(range(args.nb_classes)))  # 2分类时,label_binarize 对 targets 没用,因为 0,1即可表示2类,而不是 10 和 01 来表示
    # print(all_targets.shape, all_probability.shape, all_targets_bin.shape)  # (170,) (170, 2) (170, 1)
    
    if len(unique_classes) < 2:
        print("Warning: Only one class present in targets. AUC is undefined. 用 acc 代替 auc")
        auc_value = metric_logger.acc1.global_avg
    else:
        if args.nb_classes == 2:
            auc_value = roc_auc_score(all_targets_bin, all_probability[:, 1], average='micro', multi_class='ovr')  # 使用 one-vs-rest (ovr) 来计算多分类 AUC
        else:
            if len(unique_classes) == args.nb_classes:
                auc_value = roc_auc_score(all_targets_bin, all_probability, average='micro', multi_class='ovr')  # 使用 one-vs-rest (ovr) 来计算多分类 AUC
            else:
                auc_list = []
                for cls in np.unique(all_targets.astype(int)):
                    y_true_cls = all_targets_bin[:, cls]  # 通过 cls 使得对齐同一类的所有样本 
                    y_score_cls = all_probability[:, cls]
                    if len(np.unique(y_true_cls)) < 2:
                        print(f"类别 {cls} 没有正负样本,跳过 AUC 计算")
                        continue
                    auc_cls = roc_auc_score(y_true_cls, y_score_cls)
                    auc_list.append(auc_cls)
                    auc_value = np.mean(auc_list)

    # 计算多分类 F1 分数
    all_predictions = np.argmax(outputs.cpu().numpy(), axis=1)
    # print(all_predictions.shape)  # (170,)
    try:
        f1_value = f1_score(all_targets, all_predictions, average='macro', zero_division=0)  # 使用 macro 平均来计算 F1 分数
    except Exception as e:
        print("F1 computation failed:", str(e))
        f1_value = float('nan')

    outputs = outputs.numpy()  # (170, 2)  # 就是 all_probability
    # targets = label_binarize(targets.numpy(), classes=[i for i in range(args.nb_classes)])  # (170, 1)  就是 all_targets_bin
    
    if len(unique_classes) >= 2:
        if args.nb_classes == 2:
            for i in range(args.nb_classes - 1):
                fpr, tpr, thresholds = roc_curve(all_targets_bin, outputs[:, 1])
                Youden_index = np.argmax(tpr - fpr)
                optimal_threshold = thresholds[Youden_index]
                print(optimal_threshold, fpr[Youden_index], tpr[Youden_index])
        else:
            for i in range(args.nb_classes):
                if len(np.unique(all_targets_bin[:, i])) < 2:
                    print(f"Class {i} has only one label type. Skip ROC curve.")
                    continue
                fpr, tpr, thresholds = roc_curve(all_targets_bin[:, i], outputs[:, i])
                Youden_index = np.argmax(tpr - fpr)
                optimal_threshold = thresholds[Youden_index]
                print(optimal_threshold, fpr[Youden_index], tpr[Youden_index])

    # === Recall（召回率）===
    # 与你 F1 一致,先给一个 micro,再给一个 macro（可选）
    recall_micro = recall_score(all_targets, all_predictions, average='micro', zero_division=0)
    recall_macro = recall_score(all_targets, all_predictions, average='macro', zero_division=0)

    # === Average Precision（PR-AUC / AP）===
    # 注意:AP 是基于“概率分数”而不是离散预测；二分类和多分类略有区别
    if len(unique_classes) < 2:
        print("Warning: Only one class present in targets. AP is undefined. 用 acc 代替 ap")
        ap_value = metric_logger.acc1.global_avg
    else:
        if args.nb_classes == 2:
            # 二分类:直接用阳性类概率
            # 这里 y_true 建议用 0/1 向量；你已经有 all_targets_bin shape (N,1),也可以用 all_targets
            y_true_bin = all_targets_bin.ravel()  # (N,)
            y_score_pos = outputs[:, 1]           # (N,)
            try:
                ap_value = average_precision_score(y_true_bin, y_score_pos)
            except ValueError:
                print("AP computation failed for binary. Fallback to NaN.")
                ap_value = float('nan')
        else:
            # 多分类（单标签,多类）:用 one-vs-rest 方式计算 macro-AP
            # 要求 all_targets_bin 为 (N, C),outputs 为 (N, C) 的概率
            # 若某类在验证集没有正样本,average_precision_score 会报错；改为逐类计算并取有效类的平均
            ap_list = []
            for c in range(args.nb_classes):
                y_true_c = all_targets_bin[:, c]
                y_score_c = outputs[:, c]
                if len(np.unique(y_true_c)) < 2:
                    print(f"Class {c} has only one label type. Skip AP for this class.")
                    continue
                ap_c = average_precision_score(y_true_c, y_score_c)
                ap_list.append(ap_c)
            ap_value = np.mean(ap_list) if len(ap_list) > 0 else float('nan')

    # （可选）若需要每类的最佳 PR 阈值,也可像你计算 ROC 阈值那样做:
    # for c in range(args.nb_classes):
    #     if len(np.unique(all_targets_bin[:, c])) < 2:
    #         continue
    #     precision, recall, pr_thresholds = precision_recall_curve(all_targets_bin[:, c], outputs[:, c])
    #     # 例如最大化 F1 的阈值
    #     f1_scores = 2 * precision * recall / (precision + recall + 1e-12)
    #     best_idx = np.argmax(f1_scores)
    #     best_thr = pr_thresholds[best_idx] if best_idx < len(pr_thresholds) else 1.0
    #     print(f"[PR] class={c} best_thr={best_thr:.4f}, P={precision[best_idx]:.3f}, R={recall[best_idx]:.3f}")

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}, cm, auc_value, f1_value, recall_macro, ap_value


@torch.no_grad()
def plot_matrix(cm, classes, save_path, title=None, cmap=plt.cm.Blues):
    # plt.rcParams['font.sans-serif'] = ['KaiTi', 'SimHei', 'FangSong']  # 汉字字体,优先使用楷体，如果找不到楷体，则使用黑体
    plt.rcParams['font.size'] = 10  # 字体大小
    plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

    # 按行进行归一化
    cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    # print("Normalized confusion matrix")
    str_cm = cm.astype(str).tolist()
    # for row in str_cm:
    #     print('\t'.join(row))
    # 占比1%以下的单元格，设为0，防止在最后的颜色中体现出来
    # for i in range(cm.shape[0]):
    #     for j in range(cm.shape[1]):
    #         if int(cm[i, j]*100 + 0.5) == 0:
    #             cm[i, j] = 0

    fig, ax = plt.subplots()
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    # ax.figure.colorbar(im, ax=ax) # 侧边的颜色条带

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           title=title,
           ylabel='Actual',
           xlabel='Predicted')

    # 通过绘制格网，模拟每个单元格的边框
    ax.set_xticks(np.arange(cm.shape[1]+1)-.5, minor=True)
    ax.set_yticks(np.arange(cm.shape[0]+1)-.5, minor=True)
    ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.2)
    ax.tick_params(which="minor", bottom=False, left=False)

    # 将x轴上的lables旋转45度
    # plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
    #          rotation_mode="anchor")

    # 标注百分比信息
    fmt = '.2f'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] >= 0.0001:
                ax.text(j, i, format(cm[i, j]*100, fmt) + '%',
                        ha="center", va="center",
                        color="white"  if cm[i, j] > thresh else "black")
    fig.tight_layout()
    plt.savefig(save_path, dpi=600)
    # plt.show()
    plt.close()



# 颜色映射
class_colors = {
    0: 'green',
    1: 'yellow',
    2: 'red',
    3: 'blue',
    4: 'brown',
}
# 类别名称
class_names = {
    0: 'Normal',
    1: 'Shadow',
    2: 'Fold',
    3: 'Hole',
    4: 'Cut',
}
# ['Normal', 'Shadow', 'Fold', 'Hole', 'Cut']


@torch.no_grad()
def comprehensive_evaluation(data_loader, model, device, args):
    """
    验证：
      - 计算 Acc@1 / Acc@5 / loss
      - 计算多分类 AUC、F1、micro-recall、AP（PR-AUC）
      - 计算混淆矩阵 cm
      - 额外绘制：
          * 每一类的 PR 曲线 + 综合 PR 曲线
          * 每一类的 ROC 曲线 + 综合 ROC 曲线
      - 额外计算：
          * 每一类的敏感度(sensitivity) 和 特异性(specificity)
          * 整体宏平均敏感度/特异性（macro）
    """
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Val:'

    # switch to evaluation mode
    model.eval()

    cm = np.zeros((args.nb_classes, args.nb_classes), dtype=np.float64)

    # outputs: 累积所有样本的 softmax 概率  [N, C]
    outputs = torch.empty((0, args.nb_classes))
    # targets: 累积所有样本的 label  [N]
    targets = torch.empty(0, dtype=torch.long)

    for batch in metric_logger.log_every(data_loader, 50, header):
        batchdatas = batch[0]
        label = batch[1]

        images       = batchdatas["image"]          # [B, 3, H, W]
        mask_inputs  = batchdatas["mask_inputs"]    # [B, 1, 256, 256]
        orig_sizes   = batchdatas["original_size"]  # [B, 2]
        # print(images.shape, mask_inputs.shape)
        images      = images.to(device, non_blocking=True)
        mask_inputs = mask_inputs.to(device, non_blocking=True)
        label       = label.to(device, non_blocking=True)

        B = images.shape[0]

        # 组装 Sam.forward 需要的 batched_input: List[Dict]
        batched_input = []
        for i in range(B):
            batched_input.append(
                {
                    "image": images[i],                               # [3, H, W]
                    "original_size": tuple(orig_sizes[i].tolist()),   # (H_orig, W_orig)
                    # 每张图上有 1 个 mask_input : [1, 1, 256, 256]
                    "mask_inputs": mask_inputs[i].unsqueeze(0),       # [1, 1, 256, 256]
                }
            )

        # compute output
        with torch.cuda.amp.autocast():
            output_list = model(batched_input, multimask_output=False)
            # output_list 是一个长度 B 的 list，每个元素是 dict，含 "class_logits"
            output = torch.cat(
                [out["class_logits"] for out in output_list],
                dim=0
            )  # [B, num_classes]

            # 累积 softmax 概率和目标
            probs = torch.softmax(output, dim=1)  # [B, C]
            outputs = torch.cat((outputs, probs.cpu()), dim=0)
            targets = torch.cat((targets, label.cpu()), dim=0)

            predict = torch.max(output, 1)[1]  # [B]

            for i in range(B):
                cm[label[i].item(), predict[i].item()] += 1

            loss = criterion(output, label)

        acc1, acc5 = accuracy(output, label, topk=(1, 5))

        batch_size = label.shape[0]
        metric_logger.update(loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.loss))


    all_targets = targets.numpy()            # [N]
    all_probability = outputs.numpy()       # [N, C]
    unique_classes = np.unique(all_targets)
    all_targets_bin = label_binarize(all_targets, classes=list(range(args.nb_classes)))  # [N, C] 或 [N,1]

    # ================= AUC =================
    if len(unique_classes) < 2:
        print("Warning: Only one class present in targets. AUC is undefined. 用 acc 代替 auc")
        auc_value = metric_logger.acc1.global_avg
    else:
        if args.nb_classes == 2:
            # 二分类：用阳性类概率
            auc_value = roc_auc_score(
                all_targets_bin,
                all_probability[:, 1],
                average='micro',
                multi_class='ovr'
            )
        else:
            if len(unique_classes) == args.nb_classes:
                auc_value = roc_auc_score(
                    all_targets_bin,
                    all_probability,
                    average='micro',
                    multi_class='ovr'
                )
            else:
                auc_list = []
                for cls in np.unique(all_targets.astype(int)):
                    y_true_cls = all_targets_bin[:, cls]
                    y_score_cls = all_probability[:, cls]
                    if len(np.unique(y_true_cls)) < 2:
                        print(f"类别 {cls} 没有正负样本,跳过 AUC 计算")
                        continue
                    auc_cls = roc_auc_score(y_true_cls, y_score_cls)
                    auc_list.append(auc_cls)
                auc_value = np.mean(auc_list) if len(auc_list) > 0 else float('nan')

    # ================= F1 =================
    all_predictions = np.argmax(all_probability, axis=1)
    try:
        f1_value = f1_score(all_targets, all_predictions, average='macro', zero_division=0)
    except Exception as e:
        print("F1 computation failed:", str(e))
        f1_value = float('nan')

    # ================= Recall（敏感度的 micro 版本） =================
    recall_micro = recall_score(all_targets, all_predictions, average='micro', zero_division=0)
    recall_macro = recall_score(all_targets, all_predictions, average='macro', zero_division=0)

    # ================= AP（PR-AUC） overall =================
    if len(unique_classes) < 2:
        print("Warning: Only one class present in targets. AP is undefined. 用 acc 代替 ap")
        ap_value = metric_logger.acc1.global_avg
    else:
        if args.nb_classes == 2:
            y_true_bin = all_targets_bin.ravel()      # [N]
            y_score_pos = all_probability[:, 1]       # [N]
            try:
                ap_value = average_precision_score(y_true_bin, y_score_pos)
            except ValueError:
                print("AP computation failed for binary. Fallback to NaN.")
                ap_value = float('nan')
        else:
            ap_list = []
            for c in range(args.nb_classes):
                y_true_c = all_targets_bin[:, c]
                y_score_c = all_probability[:, c]
                if len(np.unique(y_true_c)) < 2:
                    print(f"Class {c} has only one label type. Skip AP for this class.")
                    continue
                ap_c = average_precision_score(y_true_c, y_score_c)
                ap_list.append(ap_c)
            ap_value = np.mean(ap_list) if len(ap_list) > 0 else float('nan')

    # ================= Youden 阈值（保留原逻辑） =================
    if len(unique_classes) >= 2:
        if args.nb_classes == 2:
            fpr, tpr, thresholds = roc_curve(all_targets_bin.ravel(), all_probability[:, 1])
            Youden_index = np.argmax(tpr - fpr)
            optimal_threshold = thresholds[Youden_index]
            print(optimal_threshold, fpr[Youden_index], tpr[Youden_index])
        else:
            for i in range(args.nb_classes):
                if len(np.unique(all_targets_bin[:, i])) < 2:
                    print(f"Class {i} has only one label type. Skip ROC curve.")
                    continue
                fpr, tpr, thresholds = roc_curve(all_targets_bin[:, i], all_probability[:, i])
                Youden_index = np.argmax(tpr - fpr)
                optimal_threshold = thresholds[Youden_index]
                print(optimal_threshold, fpr[Youden_index], tpr[Youden_index])

    # ================= 新增：每一类敏感度 & 特异性 =================
    # cm: [C, C], cm[i,j] = 真值为 i，预测为 j
    cm_sum = cm.sum()
    sens_per_class = []
    spec_per_class = []

    print("\n=== Per-class Sensitivity (Recall) and Specificity ===")
    for c in range(args.nb_classes):
        TP = cm[c, c]
        FN = cm[c, :].sum() - TP
        FP = cm[:, c].sum() - TP
        TN = cm_sum - TP - FN - FP

        sens = TP / (TP + FN) if (TP + FN) > 0 else np.nan  # sensitivity = TP / (TP+FN)
        spec = TN / (TN + FP) if (TN + FP) > 0 else np.nan  # specificity = TN / (TN+FP)

        sens_per_class.append(sens)
        spec_per_class.append(spec)

        print(f"Class {c} ({class_names.get(c, str(c))}): "
              f"sensitivity = {sens:.4f}, specificity = {spec:.4f}")

    sens_per_class = np.array(sens_per_class)
    spec_per_class = np.array(spec_per_class)

    sens_macro = np.nanmean(sens_per_class)
    spec_macro = np.nanmean(spec_per_class)

    print(f"\nMacro-averaged sensitivity: {sens_macro:.4f}")
    print(f"Macro-averaged specificity: {spec_macro:.4f}")

    # （micro 版敏感度其实就是 recall_micro，这里提示一下）
    print(f"Micro-averaged sensitivity (same as recall_micro): {recall_micro:.4f}")

    # ================= 额外：绘制 PR & ROC 曲线 =================
    try:
        if len(unique_classes) >= 2:

            # ---------- 1. 每类 PR / AP / Recall ----------
            aps_per_class = []
            recalls_per_class = []
            all_precisions = []
            all_recalls = []
            valid_class_indices = []

            for c in range(args.nb_classes):
                if len(np.unique(all_targets_bin[:, c])) < 2:
                    print(f"Class {c} has only one label type. Skip PR/ROC for this class.")
                    continue

                valid_class_indices.append(c)

                precision_c, recall_c, _ = precision_recall_curve(
                    all_targets_bin[:, c],
                    all_probability[:, c]
                )
                ap_c = average_precision_score(all_targets_bin[:, c], all_probability[:, c])

                # 0.5 阈值下的 recall（per-class）
                y_pred_bin_c = (all_probability[:, c] > 0.5).astype(int)
                recall_val_c = recall_score(all_targets_bin[:, c], y_pred_bin_c)

                aps_per_class.append(ap_c)
                recalls_per_class.append(recall_val_c)
                all_precisions.append(precision_c)
                all_recalls.append(recall_c)

            if len(valid_class_indices) > 0:
                min_len_p = min(len(p) for p in all_precisions)
                prec_trunc = np.array([p[:min_len_p] for p in all_precisions])
                mean_precision = prec_trunc.mean(axis=0)

                min_len_r = min(len(r) for r in all_recalls)
                rec_trunc = np.array([r[:min_len_r] for r in all_recalls])
                mean_recall = rec_trunc.mean(axis=0)
            else:
                mean_precision = None
                mean_recall = None

            # ---------- 2. 每类 ROC / AUC ----------
            fprs = []
            tprs = []
            roc_aucs = []
            for idx, c in enumerate(valid_class_indices):
                fpr_c, tpr_c, _ = roc_curve(all_targets_bin[:, c], all_probability[:, c])
                auc_c = auc(fpr_c, tpr_c)
                fprs.append(fpr_c)
                tprs.append(tpr_c)
                roc_aucs.append(auc_c)

            if len(fprs) > 0:
                mean_fpr = np.linspace(0, 1, 100)
                mean_tpr = np.zeros_like(mean_fpr)
                for fpr_c, tpr_c in zip(fprs, tprs):
                    mean_tpr += np.interp(mean_fpr, fpr_c, tpr_c)
                mean_tpr /= len(fprs)
            else:
                mean_fpr, mean_tpr = None, None

            # ---------- 3. 绘制 PR 曲线图 ----------
            if (mean_precision is not None) and (mean_recall is not None):
                plt.figure(figsize=(8, 6))
                for idx, c in enumerate(valid_class_indices):
                    precision_c = all_precisions[idx]
                    recall_c = all_recalls[idx]
                    ap_c = aps_per_class[idx]
                    rec_c = recalls_per_class[idx]
                    plt.plot(
                        recall_c,
                        precision_c,
                        label=f'{class_names.get(c, str(c))} (AP = {ap_c:.4f}, recall = {rec_c:.4f})',
                        color=class_colors.get(c, None),
                        linestyle='--'
                    )
                plt.plot(
                    mean_recall,
                    mean_precision,
                    label=f'Overall (AP = {ap_value:.4f}, Recall = {recall_macro:.4f})',
                    color='black'
                )
                plt.xlabel('Recall')
                plt.ylabel('Precision')
                plt.title('Precision-Recall Curve')
                plt.legend()
                plt.savefig(f'{args.output_dir}/pr_curve.png', dpi=600)
                plt.close()

            # ---------- 4. 绘制 ROC 曲线图 ----------
            if (mean_fpr is not None) and (mean_tpr is not None):
                plt.figure(figsize=(8, 6))
                for idx, c in enumerate(valid_class_indices):
                    fpr_c = fprs[idx]
                    tpr_c = tprs[idx]
                    auc_c = roc_aucs[idx]
                    plt.plot(
                        fpr_c,
                        tpr_c,
                        label=f'{class_names.get(c, str(c))} (AUC = {auc_c:.4f})',
                        color=class_colors.get(c, None),
                        linestyle='--'
                    )
                plt.plot(
                    mean_fpr,
                    mean_tpr,
                    label=f'Overall (AUC = {auc_value:.4f})',
                    color='black'
                )
                plt.plot([0, 1], [0, 1], 'k--')
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('ROC Curve')
                plt.legend()
                plt.savefig(f'{args.output_dir}/roc_curve.png', dpi=600)
                plt.close()

    except Exception as e:
        print("Plot PR/ROC curves failed in evaluate():", str(e))

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}, cm, auc_value, f1_value, recall_macro, ap_value
