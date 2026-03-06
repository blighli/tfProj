import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import DataLoader
import torch.nn.functional as F

# 简单 CNN 模型（适用于小数据集）
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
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

# 迁移学习模型（推荐用于大多数情况）
def create_transfer_learning_model(num_classes=10, model_name='resnet50'):
    """创建迁移学习模型"""
    try:
        if model_name == 'resnet50':
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        elif model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        elif model_name == 'mobilenet_v2':
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        else:
            raise ValueError(f"不支持的模型: {model_name}")
    except Exception as e:
        print(f"加载预训练权重失败: {e}")
        print("使用随机初始化的模型...")
        if model_name == 'resnet50':
            model = models.resnet50(weights=None)
        elif model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(weights=None)
        elif model_name == 'mobilenet_v2':
            model = models.mobilenet_v2(weights=None)
        else:
            raise ValueError(f"不支持的模型: {model_name}")

    # 冻结所有层
    for param in model.parameters():
        param.requires_grad = False

    # 替换分类器
    if hasattr(model, 'fc'):  # ResNet
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
    elif hasattr(model, 'classifier'):  # EfficientNet, MobileNet
        if isinstance(model.classifier, nn.Sequential):  # EfficientNet
            num_features = model.classifier[1].in_features
            model.classifier[1] = nn.Sequential(
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, num_classes)
            )
        else:  # MobileNet
            num_features = model.classifier[1].in_features
            model.classifier[1] = nn.Sequential(
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, num_classes)
            )

    return model

# 数据变换
def get_data_transforms():
    """获取训练和验证数据变换"""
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

    return train_transform, val_transform

# 训练函数
def train_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个epoch"""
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

# 验证函数
def validate_epoch(model, val_loader, criterion, device):
    """验证一个epoch"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / len(val_loader), 100. * correct / total

# 主函数示例
def main():
    print("开始 PyTorch 模型架构演示...")
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建模型（选择一个）
    # model = SimpleCNN(num_classes=10)  # 简单 CNN
    model = create_transfer_learning_model(num_classes=10, model_name='resnet50')  # 迁移学习

    model = model.to(device)

    # 配置优化器和损失函数
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    print("模型创建成功！")
    print(f"模型类型: {type(model).__name__}")
    print(f"输入大小: 期望 224x224x3 图像")

    # 这里可以添加数据加载和训练循环
    # 示例：假设你有 train_loader 和 val_loader
    # for epoch in range(10):
    #     train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    #     val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
    #     print(f'Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

if __name__ == "__main__":
    main()