---
name: pytorch-model-architecture
description: '**WORKFLOW SKILL** — 为图像分类任务选择和构建常见的 PyTorch 模型架构。USE FOR: 快速原型设计图像分类模型；迁移学习和微调预训练模型；自定义模型架构设计。DO NOT USE FOR: 非图像任务（如 NLP、时序）；需要自定义训练循环的高级研究；非深度学习方法。INVOKES: 代码生成用于模型定义、编译和训练。'
---

# PyTorch 模型架构

## 决策流程

| 场景 | 推荐方法 |
|------|----------|
| 快速原型，小数据集 | 简单 CNN（3-5 层卷积） |
| 中等数据集（1k-10k 图像） | 迁移学习（ResNet、EfficientNet） |
| 大数据集（>10k 图像） | 高级架构（Vision Transformer、ConvNeXt）或从头训练 |
| 资源受限（移动/嵌入式） | 轻量级模型（MobileNet、ShuffleNet） |
| 高精度优先 | EfficientNet-B0 到 B7 或 Swin Transformer |

## 快速参考

### 简单 CNN（适用于小数据集）
```python
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 28 * 28, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 128 * 28 * 28)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

model = SimpleCNN(num_classes=10)
```

### 迁移学习（推荐用于大多数情况）
```python
from torchvision import models
import torch.nn as nn

# 加载预训练模型
model = models.resnet50(pretrained=True)

# 冻结所有层
for param in model.parameters():
    param.requires_grad = False

# 替换分类器
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_features, 512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, num_classes)
)
```

### 微调预训练模型
```python
# 解冻最后几层进行微调
for name, param in model.named_parameters():
    if 'layer4' in name or 'fc' in name:  # 解冻最后几层
        param.requires_grad = True

# 使用较小的学习率
optimizer = torch.optim.Adam([
    {'params': model.fc.parameters()},
    {'params': [p for n, p in model.named_parameters() if 'layer4' in n], 'lr': 1e-4}
], lr=1e-3)
```

## 工作流程

### 1. 选择架构

根据数据集大小和计算资源选择：
- **小数据集 (<1k)**：简单 CNN 或迁移学习
- **中等数据集 (1k-10k)**：迁移学习 + 数据增强
- **大数据集 (>10k)**：高级架构或从头训练

### 2. 构建模型

选择预训练模型或定义自定义架构：
- 迁移学习：使用 `torchvision.models` 中的模型
- 自定义：继承 `nn.Module` 类

### 3. 配置优化器和损失函数

选择合适的优化器和损失函数：
```python
import torch.optim as optim
import torch.nn as nn

criterion = nn.CrossEntropyLoss()  # 多分类
# criterion = nn.BCEWithLogitsLoss()  # 二分类

optimizer = optim.Adam(model.parameters(), lr=0.001)
# optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
```

### 4. 训练和评估

使用训练循环训练模型，监控训练/验证指标。

### 5. 微调（可选）

如果过拟合或准确率不理想，解冻部分层进行微调。

## 质量检查

- [ ] 模型输出形状与类别数匹配
- [ ] 输入形状与数据集一致
- [ ] 损失函数与标签编码匹配
- [ ] 优化器学习率适合迁移学习（通常较小）
- [ ] 训练/验证损失曲线合理（无严重过拟合）
- [ ] 模型大小适合部署目标
- [ ] GPU 内存使用合理

## 常见陷阱

**输入形状不匹配：** 确保模型输入尺寸与数据变换一致。

**学习率过高：** 迁移学习时使用较小学习率（1e-4 到 1e-5）。

**忘记冻结层：** 迁移学习初期应冻结预训练层。

**损失函数不匹配：**
- 多分类：`CrossEntropyLoss`
- 二分类：`BCEWithLogitsLoss` 或 `BCELoss`
- 回归：`MSELoss`、`L1Loss`

**过拟合：** 添加 Dropout、数据增强，或减少模型复杂度。

**梯度消失/爆炸：** 使用适当的权重初始化和批归一化。

## 示例：完整迁移学习流程

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader, Dataset

# 1. 数据准备
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. 迁移学习模型
model = models.resnet50(pretrained=True)

# 冻结所有层
for param in model.parameters():
    param.requires_grad = False

# 替换分类器
num_features = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_features, 512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, num_classes)
)

# 3. 配置训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. 训练循环
def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / len(train_loader), 100. * correct / total

# 5. 微调（可选）
# 解冻最后几层
for name, param in model.named_parameters():
    if 'layer4' in name or 'fc' in name:
        param.requires_grad = True

# 使用不同的学习率
optimizer = optim.Adam([
    {'params': model.fc.parameters()},
    {'params': [p for n, p in model.named_parameters() if 'layer4' in n], 'lr': 1e-4}
], lr=1e-3)

# 训练更多轮次进行微调
for epoch in range(10):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
    print(f'Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
```

## 预训练模型选择指南

| 模型 | 大小 | 准确率 | 速度 | 适用场景 |
|------|------|--------|------|----------|
| ResNet50 | 中 | 高 | 中 | 通用分类 |
| EfficientNet-B0 | 中 | 高 | 中 | 高精度需求 |
| MobileNetV2 | 小 | 中 | 快 | 移动/嵌入式 |
| ViT-Base | 大 | 高 | 慢 | 大数据集 |
| ConvNeXt-Tiny | 中 | 高 | 中 | 现代架构 |