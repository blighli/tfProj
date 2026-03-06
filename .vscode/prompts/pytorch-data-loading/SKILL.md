---
name: pytorch-data-loading
description: '**WORKFLOW SKILL** — 使用 PyTorch 加载深度学习图像数据。USE FOR: 快速原型设计图像分类项目；从目录结构加载自定义图像数据集；准备训练/验证/测试分割。DO NOT USE FOR: 高级数据管道优化；流式传输大型数据集；非图像模态。INVOKES: 文件系统工具（列出目录、检查结构），数据加载管道的代码生成。'
---

# PyTorch 图像数据加载

## 决策流程

| 场景 | 推荐方法 |
|------|----------|
| 小数据集（<10GB），简单数据增强 | 使用 `ImageFolder` + `DataLoader` 进行基本预处理 |
| 大数据集，需要缓存/预取 | 使用 `ImageFolder` + `DataLoader` + 自定义采样器 |
| 需要自定义预处理管道 | 使用 `Dataset` 类自定义数据加载和 `map` 函数 |
| 从云存储流式传输 | 使用 `torchvision.datasets` 或云特定库 |

## 快速参考

### 标准图像分类设置
```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 数据变换
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 加载数据集
train_dataset = datasets.ImageFolder('data/train', transform=transform)
val_dataset = datasets.ImageFolder('data/val', transform=transform)

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
```

### 性能优化
```python
# 使用多个工作进程加速数据加载
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,  # 根据CPU核心数调整
    pin_memory=True,  # GPU训练时启用
    prefetch_factor=2
)
```

### 常见预处理
```python
# 数据增强变换
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 验证/测试变换（无数据增强）
val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
```

## 工作流程

按照以下步骤加载和准备图像数据：

### 1. 验证目录结构

确保您的数据遵循此结构：
```
dataset/
  train/
    class1/
    class2/
    ...
  val/
    class1/
    class2/
    ...
  test/
    class1/
    class2/
    ...
```

每个子目录将成为一个类别标签。

### 2. 定义数据变换

创建训练和验证的数据变换：
- 训练数据：包含数据增强变换
- 验证/测试数据：仅包含基本预处理

### 3. 加载数据集

使用 `ImageFolder` 或自定义 `Dataset` 类：
- `ImageFolder`：自动从文件夹结构推断标签
- 自定义 `Dataset`：更灵活的数据加载控制

### 4. 创建数据加载器

配置 `DataLoader` 参数：
- `batch_size`：根据 GPU 内存选择
- `shuffle`：训练数据设为 True，验证数据设为 False
- `num_workers`：根据 CPU 核心数设置
- `pin_memory`：GPU 训练时设为 True

### 5. 验证数据

检查批次形状和标签以确保正确加载。

## 质量检查

- [ ] 目录结构与预期格式匹配
- [ ] 所有图像加载无错误（无损坏文件）
- [ ] 批次形状正确：`(batch_size, channels, height, width)`
- [ ] 标签数量与预期类别数匹配
- [ ] 训练/验证分割适当（通常为 80/20）
- [ ] 数据变换正确应用（归一化、增强等）
- [ ] 数据加载器性能优化已配置

## 常见陷阱

**类别不平衡：** 使用 `WeightedRandomSampler` 或自定义采样器。

**内存问题：** 减少 `batch_size` 或降低 `num_workers`。

**数据泄漏：** 确保验证/测试数据变换不包含训练数据的统计信息。

**GPU 内存不足：** 启用 `pin_memory=True` 并适当调整批次大小。

**工作进程过多：** `num_workers` 不要超过 CPU 核心数。

## 示例：完整管道

```python
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# 1. 定义数据变换
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 2. 加载数据集
train_dataset = datasets.ImageFolder('data/train', transform=train_transform)
val_dataset = datasets.ImageFolder('data/val', transform=val_transform)
test_dataset = datasets.ImageFolder('data/test', transform=val_transform)

# 3. 创建数据加载器
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    prefetch_factor=2
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

# 4. 验证数据加载
print(f"训练集大小: {len(train_dataset)}")
print(f"验证集大小: {len(val_dataset)}")
print(f"测试集大小: {len(test_dataset)}")
print(f"类别数: {len(train_dataset.classes)}")
print(f"类别名称: {train_dataset.classes}")

# 5. 测试数据加载器
for images, labels in train_loader:
    print(f"批次形状: {images.shape}")
    print(f"标签形状: {labels.shape}")
    break
```