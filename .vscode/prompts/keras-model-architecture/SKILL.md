---
name: keras-model-architecture
description: '**WORKFLOW SKILL** — 为图像分类任务选择和构建常见的 Keras/TensorFlow 模型架构。USE FOR: 快速原型设计图像分类模型；迁移学习和微调预训练模型；自定义模型架构设计。DO NOT USE FOR: 非图像任务（如 NLP、时序）；需要自定义训练循环的高级研究；非深度学习方法。INVOKES: 代码生成用于模型定义、编译和训练。'
---

# Keras 模型架构

## 决策流程

| 场景 | 推荐方法 |
|------|----------|
| 快速原型，小数据集 | 简单 CNN（3-5 层卷积） |
| 中等数据集（1k-10k 图像） | 迁移学习（MobileNetV2、EfficientNetLite） |
| 大数据集（>10k 图像） | 高级架构（EfficientNet、ResNet）或从头训练 |
| 资源受限（移动/嵌入式） | 轻量级模型（MobileNet、SqueezeNet） |
| 高精度优先 | EfficientNet-B0 到 B7 或 ResNet50 |

## 快速参考

### 简单 CNN（适用于小数据集）
```python
model = keras.Sequential([
    keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    keras.layers.MaxPooling2D(2, 2),
    keras.layers.Conv2D(64, (3, 3), activation='relu'),
    keras.layers.MaxPooling2D(2, 2),
    keras.layers.Conv2D(128, (3, 3), activation='relu'),
    keras.layers.MaxPooling2D(2, 2),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(num_classes, activation='softmax')
])
```

### 迁移学习（推荐用于大多数情况）
```python
# 使用预训练模型作为特征提取器
base_model = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # 冻结基础模型

model = keras.Sequential([
    base_model,
    keras.layers.GlobalAveragePooling2D(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(num_classes, activation='softmax')
])
```

### 微调预训练模型
```python
# 先训练顶层，然后解冻部分层进行微调
base_model.trainable = True

# 冻结前面的层，只微调后面的层
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

## 工作流程

### 1. 选择架构

根据数据集大小和计算资源选择：
- **小数据集 (<1k)**：简单 CNN 或迁移学习
- **中等数据集 (1k-10k)**：迁移学习 + 数据增强
- **大数据集 (>10k)**：高级架构或从头训练

### 2. 构建模型

选择预训练模型或定义自定义架构：
- 迁移学习：使用 `keras.applications` 中的模型
- 自定义：使用 `Sequential` 或 `Functional` API

### 3. 编译模型

选择合适的优化器、损失函数和指标：
```python
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',  # 多分类
    # loss='binary_crossentropy',     # 二分类
    metrics=['accuracy']
)
```

### 4. 训练和评估

使用 `model.fit()` 训练，监控训练/验证指标。

### 5. 微调（可选）

如果过拟合或准确率不理想，解冻部分层进行微调。

## 质量检查

- [ ] 模型输出形状与类别数匹配
- [ ] 输入形状与数据集一致
- [ ] 损失函数与标签编码匹配（one-hot vs 整数）
- [ ] 优化器学习率适合迁移学习（通常较小，如 1e-5）
- [ ] 训练/验证损失曲线合理（无严重过拟合）
- [ ] 模型大小适合部署目标

## 常见陷阱

**输入形状不匹配：** 确保 `input_shape` 与数据集图像尺寸一致。

**学习率过高：** 迁移学习时使用较小学习率（1e-4 到 1e-5）。

**忘记冻结层：** 迁移学习初期应冻结预训练层。

**损失函数不匹配：** 
- 多分类（>2 类）：`categorical_crossentropy` + one-hot 编码，或 `sparse_categorical_crossentropy` + 整数标签
- 二分类：`binary_crossentropy`

**过拟合：** 添加 Dropout、数据增强，或减少模型复杂度。

## 示例：完整迁移学习流程

```python
import tensorflow as tf
from tensorflow import keras

# 加载数据
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data/train',
    image_size=(224, 224),
    batch_size=32
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data/val',
    image_size=(224, 224),
    batch_size=32
)

# 性能优化
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 归一化
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# 迁移学习
base_model = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = keras.Sequential([
    base_model,
    keras.layers.GlobalAveragePooling2D(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(num_classes, activation='softmax')
])

# 编译和训练
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# 微调（可选）
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)
```

## 预训练模型选择指南

| 模型 | 大小 | 准确率 | 速度 | 适用场景 |
|------|------|--------|------|----------|
| MobileNetV2 | 小 | 中等 | 快 | 移动/嵌入式 |
| EfficientNetB0 | 中 | 高 | 中 | 通用 |
| ResNet50 | 大 | 高 | 慢 | 高精度需求 |
| VGG16 | 很大 | 高 | 很慢 | 教学示例 |
| InceptionV3 | 大 | 高 | 中 | 通用 |