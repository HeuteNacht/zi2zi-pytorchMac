from data import DatasetFromObj
from torch.utils.data import DataLoader
from model import Zi2ZiModel
import os
import sys
import argparse
import torch
import random
import time
import math

parser = argparse.ArgumentParser(description='Train')
parser.add_argument('--experiment_dir', required=True,
                    help='experiment directory, data, samples,checkpoints,etc')
parser.add_argument('--gpu_ids', default=[], nargs='+', help="GPUs")
parser.add_argument('--image_size', type=int, default=256,
                    help="size of your input and output image")
parser.add_argument('--L1_penalty', type=int, default=100, help='weight for L1 loss')
parser.add_argument('--Lconst_penalty', type=int, default=15, help='weight for const loss')
# parser.add_argument('--Ltv_penalty', dest='Ltv_penalty', type=float, default=0.0, help='weight for tv loss')
parser.add_argument('--Lcategory_penalty', type=float, default=1.0,
                    help='weight for category loss')
parser.add_argument('--embedding_num', type=int, default=40,
                    help="number for distinct embeddings")
parser.add_argument('--embedding_dim', type=int, default=128, help="dimension for embedding")
parser.add_argument('--epoch', type=int, default=100, help='number of epoch')
parser.add_argument('--batch_size', type=int, default=16, help='number of examples in batch')
parser.add_argument('--lr', type=float, default=0.001, help='initial learning rate for adam')
parser.add_argument('--schedule', type=int, default=20, help='number of epochs to half learning rate')
parser.add_argument('--freeze_encoder', action='store_true',
                    help="freeze encoder weights during training")
parser.add_argument('--fine_tune', type=str, default=None,
                    help='specific labels id to be fine tuned')
parser.add_argument('--inst_norm', action='store_true',
                    help='use conditional instance normalization in your model')
parser.add_argument('--sample_steps', type=int, default=10,
                    help='number of batches in between two samples are drawn from validation set')
parser.add_argument('--checkpoint_steps', type=int, default=100,
                    help='number of batches in between two checkpoints')
parser.add_argument('--flip_labels', action='store_true',
                    help='whether flip training data labels or not, in fine tuning')
parser.add_argument('--random_seed', type=int, default=777,
                    help='random seed for random and pytorch')
parser.add_argument('--resume', type=int, default=None, help='resume from previous training')
parser.add_argument('--input_nc', type=int, default=3,
                    help='number of input images channels')

def chkormakedir(path):
    if not os.path.isdir(path):
        os.mkdir(path)

def main():
    args = parser.parse_args()
    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    data_dir = os.path.join(args.experiment_dir, "data")
    checkpoint_dir = os.path.join(args.experiment_dir, "checkpoint")
    chkormakedir(checkpoint_dir)
    sample_dir = os.path.join(args.experiment_dir, "sample")
    chkormakedir(sample_dir)

    start_time = time.time()

    # 1. 初始化模型
    model = Zi2ZiModel(
        input_nc=args.input_nc,
        embedding_num=args.embedding_num,
        embedding_dim=args.embedding_dim,
        Lconst_penalty=args.Lconst_penalty,
        Lcategory_penalty=args.Lcategory_penalty,
        save_dir=checkpoint_dir,
        gpu_ids=args.gpu_ids
    )
    model.setup()
    model.print_networks(True)

    # 2. 预加载一次数据集以获取每个 Epoch 的步数 (用于计算 start_epoch)
    # 这一步很快，只是为了读取长度
    temp_dataset = DatasetFromObj(
        os.path.join(data_dir, 'train.obj'),
        input_nc=args.input_nc,
        augment=True,
        bold=False,
        rotate=False,
        blur=True
    )
    steps_per_epoch = math.ceil(len(temp_dataset) / args.batch_size)
    print(f"📏 每个 Epoch 包含 {steps_per_epoch} 个 Steps")

    # 3. 智能恢复训练逻辑
    if args.resume:
        model.load_networks(args.resume)
        global_steps = args.resume
        start_epoch = global_steps // steps_per_epoch
        print(f"🔄 恢复训练模式: 从 Epoch {start_epoch}, Step {global_steps} 继续...")

        # 【关键修复】如果恢复的步数很多，需要手动衰减学习率以匹配当前进度
        # 例如：如果 schedule 是 10，你从 Epoch 35 开始，那么需要衰减 3 次
        decay_times = start_epoch // args.schedule
        if decay_times > 0:
            print(f"📉 检测到跳过 {start_epoch} 个 Epoch，正在自动执行 {decay_times} 次学习率衰减...")
            for _ in range(decay_times):
                model.update_lr()
    else:
        global_steps = 0
        start_epoch = 0

    # 4. 加载验证集 (只加载一次)
    val_dataset = DatasetFromObj(os.path.join(data_dir, 'val.obj'), input_nc=args.input_nc)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # 5. 开始循环 (从 start_epoch 开始，而不是 0)
    for epoch in range(start_epoch, args.epoch):
        # 保持原有逻辑：每个 Epoch 重新创建 dataset 以应用不同的随机增强
        train_dataset = DatasetFromObj(
            os.path.join(data_dir, 'train.obj'),
            input_nc=args.input_nc,
            augment=True,
            bold=False,
            rotate=False,
            blur=True,
        )
        total_batches = math.ceil(len(train_dataset) / args.batch_size)
        dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

        for bid, batch in enumerate(dataloader):
            model.set_input(batch[0], batch[2], batch[1])
            const_loss, l1_loss, category_loss, cheat_loss = model.optimize_parameters()
            
            if bid % 100 == 0:
                passed = time.time() - start_time
                log_format = "Epoch: [%2d], [%4d/%4d] time: %4.2f, d_loss: %.5f, g_loss: %.5f, " + \
                             "category_loss: %.5f, cheat_loss: %.5f, const_loss: %.5f, l1_loss: %.5f"
                print(log_format % (epoch, bid, total_batches, passed, model.d_loss.item(), model.g_loss.item(),
                                    category_loss, cheat_loss, const_loss, l1_loss))
            
            # 保存 Checkpoint
            if global_steps % args.checkpoint_steps == 0 and global_steps != args.resume:
                model.save_networks(global_steps)
                print("Checkpoint: save checkpoint step %d" % global_steps)
            
            # 保存采样图片
            if global_steps % args.sample_steps == 0:
                for vbid, val_batch in enumerate(val_dataloader):
                    model.sample(val_batch, os.path.join(sample_dir, str(global_steps)))
                print("Sample: sample step %d" % global_steps)
            
            # 步数累加
            global_steps += 1

        # 每个 Schedule 周期衰减学习率
        if (epoch + 1) % args.schedule == 0:
            model.update_lr()

    # 循环结束后做最后的保存
    for vbid, val_batch in enumerate(val_dataloader):
        model.sample(val_batch, os.path.join(sample_dir, str(global_steps)))
    print("Checkpoint: save checkpoint step %d" % global_steps)
    model.save_networks(global_steps)


if __name__ == '__main__':
    main()
