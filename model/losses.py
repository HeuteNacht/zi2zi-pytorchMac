import torch
import torch.nn as nn

class CategoryLoss(nn.Module):
    def __init__(self, category_num):
        super(CategoryLoss, self).__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, labels):
        return self.ce(logits, labels)


class BinaryLoss(nn.Module):
    def __init__(self, real):
        super(BinaryLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.real = real

    def forward(self, logits):
        # -----------------------------------------------------------
        # 【核心修复】让生成的标签自动匹配 logits 所在的设备 (MPS/CUDA/CPU)
        # -----------------------------------------------------------
        if self.real:
            # 生成全1标签 (真实图片)，强制指定设备为 logits.device
            labels = torch.ones(logits.size(), device=logits.device)
        else:
            # 生成全0标签 (伪造图片)，强制指定设备为 logits.device
            labels = torch.zeros(logits.size(), device=logits.device)
            
        return self.bce(logits, labels)
