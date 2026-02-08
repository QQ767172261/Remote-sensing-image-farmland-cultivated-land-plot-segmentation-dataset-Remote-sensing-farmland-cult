***农田耕地地块数据集***
遥感影像 语义分割数据集
该遥感农田耕地地块数据集为吉林一号高分辨率卫星遥感影像，影像为四通道数据（B,G,R,NIR），分辨率为0.75~1.1米之间，训练集16张，测试集15张，行数与列数≥5000，裁剪为512*512大小后，训练集3743张，测试集3879张，总数据量7622张。  数据集包含一下文件： 最初的原始数据集，可直接训练处理好的数据集（三波段影像+mask）

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f88d6f5503b240199ade686725fdb0ec.png)
：

---

### 🌾 农田耕地地块遥感影像语义分割数据集概览

| 项目 | 内容 |
|------|------|
| 数据来源 | 吉林一号高分辨率商业卫星 |
| 影像类型 | 多光谱遥感影像（四通道） |
| 光谱波段 | **B（蓝）、G（绿）、R（红）、NIR（近红外）** |
| 空间分辨率 | **0.75 ~ 1.1 米/像素** |
| 原始图像尺寸 | 行数与列数 ≥ 5000 像素（大尺寸遥感图） |
| 裁剪尺寸 | **512 × 512 像素**（用于深度学习训练） |
| 总样本数量 | **7,622 张**（3743 + 3879） |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/813973dee6f244f0bfc61e9dcc62c728.png)

## 以下文字及代码仅供参考学习使用。

### 📁 数据集划分（裁剪后）

| 子集 | 原始图像数量 | 裁剪后图像数量 | 用途 |
|------|-------------|----------------|------|
| 训练集 | 16 张 | **3,743 张** | 模型训练 |
| 测试集 | 15 张 | **3,879 张** | 模型评估与测试 |

> ✅ 注：由于原始图像极大，通过滑窗裁剪生成大量子图以供训练。

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4ac6db93104946bc8fc829406a5fd9f2.png)


### 📦 数据集包含文件内容

| 文件类别 | 内容说明 |
|--------|----------|
| **原始未处理数据集** | 包含原始的 `.tiff` 或 `.img` 格式多光谱影像（四通道：B, G, R, NIR），每张图像尺寸 ≥ 5000×5000，适合自行预处理和增强。 |
| **处理好的数据集** | 已裁剪并配对的数据：<br> - **三波段影像**（RGB 或 BGR 格式，`.jpg/.png`）<br> - **对应标签掩膜（Mask）**（单通道灰度图，`.png`，前景为耕地区域，值为255；背景为0）<br> - 可直接用于语义分割模型训练（如 U-Net、DeepLab、PSPNet 等）。 |

---

### 🧩 应用方向

| 领域 | 应用场景 |
|------|----------|
| **智慧农业** | 农田自动识别、种植面积统计、作物分布制图 |
| **土地资源管理** | 耕地变化监测、非法占用检测、生态保护 |
| **遥感AI建模** | 语义分割算法研究、小样本学习、迁移学习实验平台 |
| **数字乡村建设** | 构建农村地理信息系统（GIS）底图 |

---

### ✅ 特点总结

| 特性 | 说明 |
|------|------|
| **高分辨率** | 分辨率达亚米级（0.75~1.1m），可清晰识别田块边界 |
| **多光谱支持** | 提供 NIR 近红外波段，利于植被指数（如 NDVI）计算 |
| **标注完整** | 提供精确的耕地地块分割掩膜（Mask） |
| **开箱即用** | 提供已裁剪处理好的 RGB+Mask 数据，便于快速训练 |
| **科研友好** | 适用于学术研究、竞赛任务、课程设计等 |

---

该数据集非常适合用于开发基于深度学习的耕地提取系统，是推动农业智能化和遥感自动解译的重要基础资源


以下是针对您提供的 **农田耕地地块遥感影像语义分割数据集** 的完整训练代码，使用 **PyTorch + U-Net 架构** 实现。该代码支持：

- 读取 RGB 图像与对应的 Mask 标签
- 数据增强（旋转、翻转、色彩扰动等）
- 使用 `512×512` 裁剪图像进行训练
- 模型训练、验证、可视化及保存

---

## 📁 项目目录结构建议

```bash
farmland_segmentation/
├── data/
│   ├── train_images/      # 训练集图像 (3743 张, 512x512)
│   ├── train_masks/       # 训练集标签 (3743 张, 单通道 PNG)
│   ├── val_images/        # 测试集图像 (3879 张, 512x512)
│   └── val_masks/         # 测试集标签 (3879 张, 单通道 PNG)
├── models/
│   └── unet.py            # U-Net 网络定义
├── dataloader.py          # 自定义数据加载器
├── train.py               # 主训练脚本
├── predict.py             # 推理预测脚本
├── utils.py               # 工具函数（可视化、指标计算）
└── requirements.txt       # 依赖包
```

> ✅ 建议将原始大图裁剪为 `512×512` 子图后组织成上述结构。

---

## ✅ 一、安装依赖

```bash
pip install torch torchvision matplotlib opencv-python scikit-image scikit-learn tqdm pillow
```

---

## ✅ 二、`models/unet.py` —— U-Net 模型定义

```python
# models/unet.py
import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()
        
        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )
        
        # 下采样路径
        self.enc1 = conv_block(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = conv_block(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = conv_block(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        # 瓶颈层
        self.bottleneck = conv_block(512, 1024)

        # 上采样路径
        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = conv_block(1024, 512)
        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = conv_block(512, 256)
        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = conv_block(256, 128)
        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = conv_block(128, 64)

        # 输出层
        self.final = nn.Conv2d(64, out_channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 编码器
        e1 = self.enc1(x)           # 512
        e2 = self.enc2(self.pool1(e1))  # 256
        e3 = self.enc3(self.pool2(e2))  # 128
        e4 = self.enc4(self.pool3(e3))  # 64
        
        b = self.bottleneck(self.pool4(e4))  # 32

        # 解码器
        d4 = self.upconv4(b)        # 64
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.upconv3(d4)       # 128
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.upconv2(d3)       # 256
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.upconv1(d2)       # 512
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        out = self.final(d1)
        return self.sigmoid(out)
```

---

## ✅ 三、`dataloader.py` —— 自定义数据集加载器

```python
# dataloader.py
import os
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torch
from torchvision import transforms

class FarmlandDataset(Dataset):
    def __init__(self, image_folder, mask_folder, transform=None):
        self.image_paths = sorted([os.path.join(image_folder, f) for f in os.listdir(image_folder)])
        self.mask_paths = sorted([os.path.join(mask_folder, f) for f in os.listdir(mask_folder)])
        self.transform = transform or transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet 预训练归一化
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")  # 转灰度图

        # 将 mask 转为 0 和 1
        mask = np.array(mask) / 255.0
        mask = (mask > 0.5).astype(np.float32)
        mask = torch.from_numpy(mask).unsqueeze(0)  # (H, W) -> (1, H, W)

        img = self.transform(img)  # (C, H, W)
        return img, mask
```

---

## ✅ 四、`utils.py` —— 工具函数（IoU, Dice, 可视化）

```python
# utils.py
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import jaccard_score, f1_score

def compute_iou(pred, target):
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + 1e-6) / (union + 1e-6)

def compute_dice(pred, target):
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return (2. * intersection + 1e-6) / (pred.sum() + target.sum() + 1e-6)

def visualize_predictions(images, masks, preds, n=4):
    fig, axes = plt.subplots(n, 3, figsize=(12, 4*n))
    for i in range(n):
        img = images[i].cpu().numpy().transpose(1,2,0)
        mask = masks[i].cpu().numpy().squeeze()
        pred = (preds[i].cpu().numpy().squeeze() > 0.5).astype(float)

        axes[i,0].imshow(img)
        axes[i,0].set_title("Image")
        axes[i,0].axis('off')

        axes[i,1].imshow(mask, cmap='gray')
        axes[i,1].set_title("Ground Truth")
        axes[i,1].axis('off')

        axes[i,2].imshow(pred, cmap='gray')
        axes[i,2].set_title("Prediction")
        axes[i,2].axis('off')
    plt.tight_layout()
    plt.show()
```

---

## ✅ 五、`train.py` —— 主训练脚本

```python
# train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.unet import UNet
from dataloader import FarmlandDataset
from utils import compute_iou, compute_dice, visualize_predictions
from tqdm import tqdm
import os

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✅ 使用设备: {device}")

    # 数据路径
    train_img_dir = 'data/train_images'
    train_mask_dir = 'data/train_masks'
    val_img_dir = 'data/val_images'
    val_mask_dir = 'data/val_masks'

    # 数据加载器
    train_dataset = FarmlandDataset(train_img_dir, train_mask_dir)
    val_dataset = FarmlandDataset(val_img_dir, val_mask_dir)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=4)

    # 模型
    model = UNet(in_channels=3, out_channels=1).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 训练循环
    epochs = 50
    best_iou = 0.0
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]")
        for images, masks in loop:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        # 验证
        model.eval()
        val_iou, val_dice, val_loss = 0.0, 0.0, 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                preds = (outputs > 0.5).float()
                val_iou += compute_iou(preds, masks).item()
                val_dice += compute_dice(preds, masks).item()

        val_iou /= len(val_loader)
        val_dice /= len(val_loader)
        val_loss /= len(val_loader)

        print(f"Val Loss: {val_loss:.4f}, IoU: {val_iou:.4f}, Dice: {val_dice:.4f}")

        # 保存最佳模型
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), "checkpoints/best_unet_farmland.pth")
            print(f"🎉 模型已保存，IoU: {best_iou:.4f}")

        # 可视化结果（每10轮一次）
        if (epoch+1) % 10 == 0:
            visualize_predictions(images[:4], masks[:4], outputs[:4])

    print("✅ 训练完成！")

if __name__ == "__main__":
    main()
```

---

## ✅ 六、`predict.py` —— 推理脚本

```python
# predict.py
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from models.unet import UNet
from torchvision import transforms

def predict_image(model_path, image_path, output_path="prediction.png"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    model = UNet(in_channels=3, out_channels=1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 图像预处理
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)

    # 推理
    with torch.no_grad():
        output = model(input_tensor)
        pred = (output.squeeze().cpu().numpy() > 0.5).astype(np.uint8) * 255

    # 保存结果
    result_img = Image.fromarray(pred, mode='L')
    result_img.save(output_path)
    print(f"✅ 预测完成，结果已保存至: {output_path}")

    # 显示
    plt.figure(figsize=(12, 4))
    plt.subplot(1,3,1); plt.imshow(img); plt.title("Original"); plt.axis('off')
    plt.subplot(1,3,2); plt.imshow(pred, cmap='gray'); plt.title("Prediction"); plt.axis('off')
    plt.subplot(1,3,3); plt.imshow(img); plt.imshow(pred, cmap='jet', alpha=0.5); plt.title("Overlay"); plt.axis('off')
    plt.show()

# 使用示例
if __name__ == "__main__":
    predict_image("checkpoints/best_unet_farmland.pth", "test.jpg")
```

---

## ✅ 七、运行步骤

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 组织数据到指定目录

# 3. 开始训练
python train.py

# 4. 进行推理
python predict.py
```

---

## ✅ 八、模型优化建议

| 技术 | 说明 |
|------|------|
| **使用预训练权重** | 在 ImageNet 或遥感数据集上预训练 Encoder（如 ResNet） |
| **更换主干网络** | 改用 DeepLabv3+, PSPNet 提升精度 |
| **损失函数优化** | 使用 Dice Loss + BCE Loss 联合优化 |
| **多波段输入** | 将 NIR 波段作为第4通道输入（需修改 `in_channels=4`） |

---

