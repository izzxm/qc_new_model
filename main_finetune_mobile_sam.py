# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import argparse
import datetime
import json
import numpy as np
import os
import time
import matplotlib.pyplot as plt
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn

import timm

# assert timm.__version__ == "0.3.2" # version check
from timm.models.layers import trunc_normal_
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy

import util.lr_decay as lrd
import util.misc as misc
from util.datasets import build_transform
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler


from mobile_sam_classifier import sam_model_registry

from engine_finetune import train_one_epoch, evaluate, plot_matrix, comprehensive_evaluation

from loader import CategoryMaskDataset  ##  这个数据读取需要修改


def get_args_parser():
    parser = argparse.ArgumentParser('SAM fine-tuning for image classification', add_help=False)
    parser.add_argument('--batch_size', default=8, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=20, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='vit_t', type=str,
                        help='Name of model to train')

    parser.add_argument('--input_size', default=1024, type=int,
                        help='images input size')

    parser.add_argument('--drop_path', type=float, default=0.1, metavar='PCT',
                        help='Drop path rate (default: 0.1)')

    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--layer_decay', type=float, default=0.75,
                        help='layer-wise lr decay from ELECTRA/BEiT')

    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR')

    # Augmentation parameters
    parser.add_argument('--color_jitter', type=float, default=None, metavar='PCT',
                        help='Color jitter factor (enabled only when not using Auto/RandAug)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.1,
                        help='Label smoothing (default: 0.1)')

    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')

    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0,
                        help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=0,
                        help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # * Finetuning params
    parser.add_argument('--finetune', default='',
                        help='finetune from checkpoint')
    # parser.add_argument('--global_pool', action='store_true')
    # parser.set_defaults(global_pool=True)
    # parser.add_argument('--cls_token', action='store_false', dest='global_pool',
    #                     help='Use class token instead of global pool for classification')

    # Dataset parameters
    parser.add_argument('--data_file', default='0315_ai', type=str,
                        help='dataset file')
    parser.add_argument('--es_patience', default=10, type=int,
                        help='es_patience for train')
    parser.add_argument('--nb_classes', default=5, type=int,
                        help='number of the classification types')

    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output_dir',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--checkpoint', default='./output_dir/best_checkpoint.pt',
                        help='the model for test')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation (recommended during training for faster monitor')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    return parser

    
def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    dataset_train = CategoryMaskDataset('/media/disk4/tkm/projects/QC_DL/data/train' + args.data_file + '.txt')
    dataset_val = CategoryMaskDataset('/media/disk4/tkm/projects/QC_DL/data/val' + args.data_file + '.txt')
    dataset_test = CategoryMaskDataset('/media/disk4/tkm/projects/QC_DL/data/test' + args.data_file + '.txt')

    if args.distributed:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=True)  # shuffle=True to reduce monitor bias
            sampler_test = torch.utils.data.DistributedSampler(
                dataset_test, num_replicas=num_tasks, rank=global_rank, shuffle=True)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
            sampler_test = torch.utils.data.SequentialSampler(dataset_test)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)
        sampler_test = torch.utils.data.SequentialSampler(dataset_test)

    log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)
    
    sam_checkpoint = "./mobile_sam_classifier/mobile_sam.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mobile_sam = sam_model_registry[args.model](checkpoint=sam_checkpoint, num_classes=args.nb_classes)

    # if args.finetune and not args.eval:
    #     checkpoint = torch.load(args.finetune, map_location='cpu')

    #     print("Load pre-trained checkpoint from: %s" % args.finetune)
    #     checkpoint_model = checkpoint['model']
    #     state_dict = model.state_dict()
    #     for k in ['head.weight', 'head.bias']:
    #         if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
    #             print(f"Removing key {k} from pretrained checkpoint")
    #             del checkpoint_model[k]

    #     # interpolate position embedding
    #     interpolate_pos_embed(model, checkpoint_model)

    #     # load pre-trained model
    #     msg = model.load_state_dict(checkpoint_model, strict=False)
    #     print(msg)

    #     # if args.global_pool:
    #     #     assert set(msg.missing_keys) == {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}
    #     # else:
    #     #     assert set(msg.missing_keys) == {'head.weight', 'head.bias'}

    #     # manually initialize fc layer
    #     trunc_normal_(model.head.weight, std=2e-5)

    mobile_sam.to(device)

    model_without_ddp = mobile_sam
    n_parameters = sum(p.numel() for p in mobile_sam.parameters() if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        mobile_sam = torch.nn.parallel.DistributedDataParallel(mobile_sam, device_ids=[args.gpu])
        model_without_ddp = mobile_sam.module

    # build optimizer with layer-wise lr decay (lrd)
    param_groups = lrd.param_groups_lrd2(model_without_ddp, args.weight_decay,
        no_weight_decay_list=None,
        layer_decay=args.layer_decay
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    loss_scaler = NativeScaler()

    if mixup_fn is not None:
        # smoothing is handled with mixup label transform
        criterion = SoftTargetCrossEntropy()
    elif args.smoothing > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    print("criterion = %s" % str(criterion))

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    if args.eval:
        print("只测试, 不训练:")
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        msg = mobile_sam.load_state_dict(checkpoint)
        test_stats, cm, test_auc, test_f1, test_recall, test_ap = comprehensive_evaluation(data_loader_test, mobile_sam, device, args)
        print(f"Accuracy of the network on the {len(dataset_test)} test images: {test_stats['acc1']:.1f}%")
        exit(0)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy_val = 0.0
    max_accuracy_test = 0.0
    max_val_auc = 0.0
    max_val_f1 = 0.0
    train_loss = []


    best_epoch = 0
    val_AUCs = []
    val_ACCs = []
    val_F1s = []
    val_recalls = []
    val_aps = []

    indtest_AUCs = []
    indtest_ACCs = []
    indtest_F1s = []
    indtest_recalls = []
    indtest_aps = []

    patience = 15
    real_epochs = 0

    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            mobile_sam, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad, mixup_fn,
            log_writer=log_writer,
            args=args
        )

        train_loss.append(train_stats['loss'])
        with open(os.path.join(args.output_dir, 'train_loss.txt'), 'a') as f:
            f.write(f"轮数 {epoch}: 训练集 total_loss = {train_stats['loss']}\n")


        if args.output_dir:
            if (epoch+1) % 1 == 0:
                # misc.save_model(
                #     args=args, model=mobile_sam, model_without_ddp=model_without_ddp, optimizer=optimizer,
                #     loss_scaler=loss_scaler, epoch=epoch)
                torch.save(mobile_sam.state_dict(), os.path.join(args.output_dir, "checkpoint-{}.pt".format(epoch)))


        real_epochs += 1

        val_stats, cm, val_auc, val_f1, val_recall, val_ap = evaluate(data_loader_val, mobile_sam, device, args)
        plot_matrix(cm, ['Normal', 'Shadow', 'Fold', 'Hole', 'Cut'], 
            os.path.join(args.output_dir, str(epoch) + '_valid.PNG'))
        # print(f"Accuracy of the network on the {len(dataset_val)} val images: {val_stats['acc1']:.1f}%")
        max_accuracy_val = max(max_accuracy_val, val_stats["acc1"])
        # print(f'Max accuracy: {max_accuracy_val:.2f}%')

        val_ACCs.append(val_stats['acc1'])
        val_AUCs.append(val_auc)
        val_F1s.append(val_f1)
        val_recalls.append(val_recall)
        val_aps.append(val_ap)

        with open(os.path.join(args.output_dir, 'val_metrics.txt'), 'a') as f:
            f.write(f"轮数 {epoch}: 验证集 acc = {val_stats['acc1']}, auc = {val_auc}, f1 = {val_f1}, recall = {val_recall}, ap = {val_ap}\n")


        test_stats, cm, test_auc, test_f1, test_recall, test_ap = evaluate(data_loader_test, mobile_sam, device, args)
        plot_matrix(cm, ['Normal', 'Shadow', 'Fold', 'Hole', 'Cut'], 
            os.path.join(args.output_dir, str(epoch) + '_test.PNG'))
        # print(f"Accuracy of the network on the {len(dataset_test)} test images: {test_stats['acc1']:.1f}%")
        max_accuracy_test = max(max_accuracy_test, test_stats["acc1"])
        # print(f'Max accuracy: {max_accuracy_test:.2f}%')

        indtest_ACCs.append(test_stats['acc1'])
        indtest_AUCs.append(test_auc)
        indtest_F1s.append(test_f1)
        indtest_recalls.append(test_recall)
        indtest_aps.append(test_ap)

        with open(os.path.join(args.output_dir, 'test_metrics.txt'), 'a') as f:
            f.write(f"轮数 {epoch}: 测试集 acc = {test_stats['acc1']}, auc = {test_auc}, f1 = {test_f1}, recall = {test_recall}, ap = {test_ap}\n")


        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'val_{k}': v for k, v in val_stats.items()},
                        **{f'test_{k}': v for k, v in test_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

        if epoch >= 0:
            if val_auc > max_val_auc:  
                max_val_auc = val_auc
                max_val_f1 = val_f1
                best_epoch = epoch
                torch.save(mobile_sam.state_dict(), os.path.join(args.output_dir, "best_checkpoint.pt"))
                patience = args.es_patience
            elif val_auc == max_val_auc:
                if val_f1 > max_val_f1:
                    max_val_auc = val_auc
                    max_val_f1 = val_f1
                    best_epoch = epoch
                    torch.save(mobile_sam.state_dict(), os.path.join(args.output_dir, "best_checkpoint.pt"))
                    patience = args.es_patience   
                else:
                    patience -= 1
                    if patience == 0:
                        print('Early stopping. Best Val roc_auc: {:.3f}'.format(max_val_auc))
                        with open(os.path.join(args.output_dir, 'val_metrics.txt'), 'a') as f:
                            f.write(f"Early stopping. 此时最好轮数 {best_epoch}, 最好验证集 auc = {max_val_auc}\n")
                        break              
            else:
                patience -= 1
                if patience == 0:
                    print('Early stopping. Best Val roc_auc: {:.3f}'.format(max_val_auc))
                    with open(os.path.join(args.output_dir, 'val_metrics.txt'), 'a') as f:
                        f.write(f"Early stopping. 此时最好轮数 {best_epoch}, 最好验证集 auc = {max_val_auc}\n")
                    break


    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    plt.figure(figsize=(10, 6))
    plt.plot(range(args.start_epoch+1, len(train_loss)+1), train_loss, label='Train loss', color='blue')
    plt.xlabel('Epoch')
    plt.ylabel('loss')
    plt.title('Training loss over Epochs')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.output_dir, 'train_loss.png'))
    plt.close()

    with open(os.path.join(args.output_dir, 'val_metrics.txt'), 'a') as f:
        f.write(f"最好轮数 {best_epoch}, 最好验证集 auc = {max_val_auc}\n\n")

if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
