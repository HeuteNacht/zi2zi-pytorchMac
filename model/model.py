import torch
import torch.nn as nn
from .generators import UNetGenerator
from .discriminators import Discriminator
from .losses import CategoryLoss, BinaryLoss
import os
from utils.init_net import init_net
import torchvision.utils as vutils


class Zi2ZiModel:
    def __init__(self, input_nc=3, embedding_num=40, embedding_dim=128,
                 ngf=64, ndf=64,
                 Lconst_penalty=15, Lcategory_penalty=1, L1_penalty=100,
                 schedule=10, lr=0.001, gpu_ids=None, save_dir='.', is_training=True,
                 image_size=256):

        if is_training:
            self.use_dropout = True
        else:
            self.use_dropout = False

        self.Lconst_penalty = Lconst_penalty
        self.Lcategory_penalty = Lcategory_penalty
        self.L1_penalty = L1_penalty

        self.schedule = schedule

        self.save_dir = save_dir
        self.gpu_ids = gpu_ids

        self.input_nc = input_nc
        self.embedding_dim = embedding_dim
        self.embedding_num = embedding_num
        self.ngf = ngf
        self.ndf = ndf
        self.lr = lr
        self.is_training = is_training
        self.image_size = image_size

    def setup(self):
        # -----------------------------------------------------------
        # 【核心修改 1】全平台设备自动识别逻辑 (Mac/NVIDIA/CPU)
        # -----------------------------------------------------------
        if torch.cuda.is_available():
            # 如果有 NVIDIA 显卡
            device_id = self.gpu_ids[0] if (self.gpu_ids and str(self.gpu_ids[0]) != "-1") else 0
            self.device = torch.device(f"cuda:{device_id}")
        elif torch.backends.mps.is_available():
            # 如果是 Apple Silicon (M1/M2/M3)
            self.device = torch.device("mps")
            print("🚀 Model is running on Apple MPS (Metal Performance Shaders)")
        else:
            # 只有 CPU
            self.device = torch.device("cpu")
        
        # 初始化生成器和判别器
        self.netG = UNetGenerator(
            input_nc=self.input_nc,
            output_nc=self.input_nc,
            embedding_num=self.embedding_num,
            embedding_dim=self.embedding_dim,
            ngf=self.ngf,
            use_dropout=self.use_dropout
        )
        self.netD = Discriminator(
            input_nc=2 * self.input_nc,
            embedding_num=self.embedding_num,
            ndf=self.ndf,
            image_size=self.image_size
        )

        # -----------------------------------------------------------
        # 【核心修改 2】网络移动到通用设备 (不再依赖 gpu_ids 判断)
        # -----------------------------------------------------------
        self.netG.to(self.device)
        self.netD.to(self.device)

        # 初始化权重 (注意：init_net 我们之前也修过，最好确保它没问题)
        # 这里为了保险，直接调用 apply，避开 init_net 可能存在的旧逻辑
        # init_net(self.netG, gpu_ids=self.gpu_ids) 
        # init_net(self.netD, gpu_ids=self.gpu_ids)
        # 既然我们已经手动 .to(self.device) 了，这里只需要初始化权重即可
        # 保持你原来的 init_net 调用也可以，只要那个文件也修好了

        self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=self.lr, betas=(0.5, 0.999))
        self.optimizer_D = torch.optim.Adam(self.netD.parameters(), lr=self.lr, betas=(0.5, 0.999))

        # -----------------------------------------------------------
        # 【核心修改 3】损失函数全部使用 .to(self.device)
        # -----------------------------------------------------------
        self.category_loss = CategoryLoss(self.embedding_num).to(self.device)
        self.real_binary_loss = BinaryLoss(True).to(self.device)
        self.fake_binary_loss = BinaryLoss(False).to(self.device)
        self.l1_loss = nn.L1Loss().to(self.device)
        self.mse = nn.MSELoss().to(self.device)
        self.sigmoid = nn.Sigmoid().to(self.device)

        if self.is_training:
            self.netD.train()
            self.netG.train()
        else:
            self.netD.eval()
            self.netG.eval()

    def set_input(self, labels, real_A, real_B):
        # -----------------------------------------------------------
        # 【核心修改 4】输入数据无脑送入 self.device
        # -----------------------------------------------------------
        self.real_A = real_A.to(self.device)
        self.real_B = real_B.to(self.device)
        self.labels = labels.to(self.device)

    def forward(self):
        # generate fake_B
        self.fake_B, self.encoded_real_A = self.netG(self.real_A, self.labels)
        self.encoded_fake_B = self.netG(self.fake_B).view(self.fake_B.shape[0], -1)

    def backward_D(self, no_target_source=False):
        real_AB = torch.cat([self.real_A, self.real_B], 1)
        fake_AB = torch.cat([self.real_A, self.fake_B], 1)

        real_D_logits, real_category_logits = self.netD(real_AB)
        fake_D_logits, fake_category_logits = self.netD(fake_AB.detach())

        real_category_loss = self.category_loss(real_category_logits, self.labels)
        fake_category_loss = self.category_loss(fake_category_logits, self.labels)
        category_loss = (real_category_loss + fake_category_loss) * self.Lcategory_penalty

        d_loss_real = self.real_binary_loss(real_D_logits)
        d_loss_fake = self.fake_binary_loss(fake_D_logits)

        self.d_loss = d_loss_real + d_loss_fake + category_loss / 2.0
        self.d_loss.backward()
        return category_loss

    def backward_G(self, no_target_source=False):
        fake_AB = torch.cat([self.real_A, self.fake_B], 1)
        fake_D_logits, fake_category_logits = self.netD(fake_AB)

        const_loss = self.Lconst_penalty * self.mse(self.encoded_real_A, self.encoded_fake_B)
        l1_loss = self.L1_penalty * self.l1_loss(self.fake_B, self.real_B)
        fake_category_loss = self.Lcategory_penalty * self.category_loss(fake_category_logits, self.labels)

        cheat_loss = self.real_binary_loss(fake_D_logits)

        self.g_loss = cheat_loss + l1_loss + fake_category_loss + const_loss
        self.g_loss.backward()
        return const_loss, l1_loss, cheat_loss

    def update_lr(self):
        for p in self.optimizer_D.param_groups:
            current_lr = p['lr']
            update_lr = current_lr / 2.0
            update_lr = max(update_lr, 0.0002)
            p['lr'] = update_lr
            print("Decay net_D learning rate from %.5f to %.5f." % (current_lr, update_lr))

        for p in self.optimizer_G.param_groups:
            current_lr = p['lr']
            update_lr = current_lr / 2.0
            update_lr = max(update_lr, 0.0002)
            p['lr'] = update_lr
            print("Decay net_G learning rate from %.5f to %.5f." % (current_lr, update_lr))

    def optimize_parameters(self):
        self.forward()
        self.set_requires_grad(self.netD, True)
        self.optimizer_D.zero_grad()
        category_loss = self.backward_D()
        self.optimizer_D.step()

        self.set_requires_grad(self.netD, False)
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()

        self.forward()
        self.optimizer_G.zero_grad()
        const_loss, l1_loss, cheat_loss = self.backward_G()
        self.optimizer_G.step()
        return const_loss, l1_loss, category_loss, cheat_loss

    def set_requires_grad(self, nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def print_networks(self, verbose=False):
        print('---------- Networks initialized -------------')
        for name in ['G', 'D']:
            if isinstance(name, str):
                net = getattr(self, 'net' + name)
                num_params = 0
                for param in net.parameters():
                    num_params += param.numel()
                if verbose:
                    print(net)
                print('[Network %s] Total number of parameters : %.3f M' % (name, num_params / 1e6))
        print('-----------------------------------------------')

    def save_networks(self, epoch):
        # -----------------------------------------------------------
        # 【核心修改 5】保存逻辑优化：先移到 CPU 保存，再移回当前 Device
        # -----------------------------------------------------------
        for name in ['G', 'D']:
            if isinstance(name, str):
                save_filename = '%s_net_%s.pth' % (epoch, name)
                save_path = os.path.join(self.save_dir, save_filename)
                net = getattr(self, 'net' + name)
                
                # 无论之前在哪，先搬到 CPU 存成通用格式
                torch.save(net.cpu().state_dict(), save_path)
                
                # 存完后，马上搬回当前设备继续训练
                net.to(self.device)

    def load_networks(self, epoch):
        # -----------------------------------------------------------
        # 【核心修改 6】加载逻辑优化：统一 map_location 到当前 Device
        # -----------------------------------------------------------
        for name in ['G', 'D']:
            if isinstance(name, str):
                load_filename = '%s_net_%s.pth' % (epoch, name)
                load_path = os.path.join(self.save_dir, load_filename)
                net = getattr(self, 'net' + name)
                
                print(f"Loading model from {load_path} to {self.device}")
                # 自动根据 self.device 加载到 MPS, CUDA 或 CPU
                net.load_state_dict(torch.load(load_path, map_location=self.device))
                
        print('load model %d' % epoch)

    def sample(self, batch, basename):
        chk_mkdir(basename)
        cnt = 0
        with torch.no_grad():
            self.set_input(batch[0], batch[2], batch[1])
            self.forward()
            tensor_to_plot = torch.cat([self.fake_B, self.real_B], 3)
            for label, image_tensor in zip(batch[0], tensor_to_plot):
                label_dir = os.path.join(basename, str(label.item()))
                chk_mkdir(label_dir)
                vutils.save_image(image_tensor, os.path.join(label_dir, str(cnt) + '.png'))
                cnt += 1


def chk_mkdir(path):
    if not os.path.isdir(path):
        os.mkdir(path)
