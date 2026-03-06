---
name: pytorch-training-pipeline
description: '**WORKFLOW SKILL** — PyTorch 模型的完整训练、评估和保存工作流程。USE FOR: 训练图像分类模型；监控训练过程；保存和加载模型；超参数调优。DO NOT USE FOR: 分布式训练；自定义训练循环；非 PyTorch 框架。INVOKES: 代码生成用于模型训练、评估、保存、加载和可视化。'
---

# PyTorch 训练管道

## 决策流程

| 场景 | 推荐方法 |
|------|----------|
| 快速训练和评估 | 基础训练循环 + 简单调度器 |
| 需要早停和学习率调度 | EarlyStopping + 学习率调度器 |
| 大数据集，需要性能优化 | 数据管道优化 + 模型检查点 |
| 需要详细监控 | TensorBoard + 自定义回调 |
| 超参数调优 | Optuna 或手动网格搜索 |

## 快速参考

### 基础训练流程
```python
import torch
import torch.nn as nn
import torch.optim as optim

# 配置训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练循环
for epoch in range(num_epochs):
    model.train()
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
```

### 使用学习率调度器
```python
from torch.optim import lr_scheduler

optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

# 或者使用 ReduceLROnPlateau
scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)

for epoch in range(num_epochs):
    # 训练代码...

    # 更新学习率
    scheduler.step()  # StepLR
    # scheduler.step(val_loss)  # ReduceLROnPlateau
```

### TensorBoard 监控
```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/experiment_1')

for epoch in range(num_epochs):
    # 训练
    model.train()
    train_loss = 0.0
    for inputs, labels in train_loader:
        # ... 训练代码 ...
        train_loss += loss.item()

    # 验证
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for inputs, labels in val_loader:
            # ... 验证代码 ...
            val_loss += loss.item()

    # 记录到 TensorBoard
    writer.add_scalar('Loss/train', train_loss/len(train_loader), epoch)
    writer.add_scalar('Loss/val', val_loss/len(val_loader), epoch)

writer.close()
# 运行: tensorboard --logdir runs
```

## 工作流程

### 1. 准备数据

确保数据已预处理并创建数据加载器：
- 应用适当的数据变换
- 创建 train/val/test 分割
- 配置 DataLoader 参数

### 2. 配置模型和优化器

设置模型、损失函数和优化器：
- 将模型移动到适当设备（GPU/CPU）
- 选择损失函数（根据任务类型）
- 选择优化器和学习率

### 3. 定义训练循环

实现训练和验证循环：
- 训练模式：计算梯度并更新参数
- 验证模式：评估模型性能（无梯度计算）

### 4. 添加监控和调度

根据需求添加监控：
- 学习率调度器
- 早停机制
- TensorBoard 日志
- 模型检查点

### 5. 训练模型

运行训练循环，监控训练过程。

### 6. 评估模型

使用测试集评估最终性能：
```python
model.eval()
test_loss = 0.0
correct = 0
total = 0
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        test_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

print(f"测试损失: {test_loss/len(test_loader):.4f}")
print(f"测试准确率: {100.*correct/total:.2f}%")
```

### 7. 保存和加载模型

保存完整模型或仅保存权重：
```python
# 保存完整模型
torch.save(model, 'model.pth')

# 保存模型状态字典
torch.save(model.state_dict(), 'model_weights.pth')

# 加载模型
model = torch.load('model.pth')
model.load_state_dict(torch.load('model_weights.pth'))
```

## 质量检查

- [ ] 模型在正确设备上（GPU/CPU）
- [ ] 梯度正确计算和更新
- [ ] 训练/验证损失下降
- [ ] 训练/验证准确率提升
- [ ] 无严重过拟合（训练/验证曲线接近）
- [ ] 测试集性能与验证集接近
- [ ] 模型文件成功保存
- [ ] 加载的模型能正确预测

## 常见陷阱

**过拟合：** 添加 Dropout、数据增强、早停，或减少模型复杂度。

**欠拟合：** 增加模型复杂度、训练更多轮次，或减少正则化。

**学习率不当：** 太高导致不收敛，太低导致训练缓慢。使用学习率调度器。

**数据泄漏：** 确保验证/测试集从未用于训练或超参数调优。

**忘记切换模式：** 训练时用 `model.train()`，验证时用 `model.eval()`。

**梯度累积：** 每次迭代前调用 `optimizer.zero_grad()`。

**GPU 内存不足：** 减少批次大小或使用梯度累积。

## 示例：完整训练管道

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.tensorboard import SummaryWriter
import time

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=25, device='cuda'):
    """
    完整的训练函数，包含早停和最佳模型保存
    """
    model = model.to(device)
    writer = SummaryWriter(f'runs/experiment_{time.time()}')

    best_acc = 0.0
    patience = 10
    counter = 0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        # 训练阶段
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.set_grad_enabled(True):
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)

        print(f'训练 损失: {epoch_loss:.4f} 准确率: {epoch_acc:.4f}')

        # 验证阶段
        model.eval()
        running_loss = 0.0
        running_corrects = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)

                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

        epoch_loss = running_loss / len(val_loader.dataset)
        epoch_acc = running_corrects.double() / len(val_loader.dataset)

        print(f'验证 损失: {epoch_loss:.4f} 准确率: {epoch_acc:.4f}')

        # 记录到 TensorBoard
        writer.add_scalar('Loss/train', epoch_loss, epoch)
        writer.add_scalar('Accuracy/train', epoch_acc, epoch)
        writer.add_scalar('Loss/val', epoch_loss, epoch)
        writer.add_scalar('Accuracy/val', epoch_acc, epoch)

        # 学习率调度
        if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
            scheduler.step(epoch_loss)
        else:
            scheduler.step()

        # 早停和最佳模型保存
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            torch.save(model.state_dict(), 'best_model.pth')
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                print("早停触发")
                break

    writer.close()
    print(f'最佳验证准确率: {best_acc:.4f}')

    # 加载最佳模型
    model.load_state_dict(torch.load('best_model.pth'))
    return model

# 使用示例
model = YourModel(num_classes=10)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

trained_model = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    scheduler=scheduler,
    num_epochs=25
)

# 测试评估
trained_model.eval()
test_correct = 0
test_total = 0
with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = trained_model(inputs)
        _, predicted = torch.max(outputs.data, 1)
        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()

print(f'测试准确率: {100 * test_correct / test_total:.2f}%')
```

## 优化器和调度器参考

| 优化器 | 参数 | 适用场景 |
|--------|------|----------|
| Adam | lr=0.001, betas=(0.9, 0.999) | 通用，适应性强 |
| SGD | lr=0.01, momentum=0.9 | 稳定收敛 |
| AdamW | lr=0.001, weight_decay=0.01 | 带有权重衰减 |

| 调度器 | 参数 | 用途 |
|--------|------|------|
| StepLR | step_size, gamma | 按步长衰减 |
| ExponentialLR | gamma | 指数衰减 |
| ReduceLROnPlateau | factor, patience | 基于指标衰减 |
| CosineAnnealingLR | T_max | 余弦退火 |

## 可视化训练历史

```python
# 使用 TensorBoard
# tensorboard --logdir runs

# 或者使用 matplotlib
import matplotlib.pyplot as plt

# 假设你保存了训练历史
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label='训练损失')
plt.plot(val_losses, label='验证损失')
plt.legend()
plt.title('损失曲线')

plt.subplot(1, 2, 2)
plt.plot(train_accs, label='训练准确率')
plt.plot(val_accs, label='验证准确率')
plt.legend()
plt.title('准确率曲线')

plt.show()
```