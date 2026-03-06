---
name: keras-image-data-loading
description: '**WORKFLOW SKILL** — 使用 Keras/TensorFlow 加载深度学习图像数据。USE FOR: 快速原型设计图像分类项目；从目录结构加载自定义图像数据集；准备训练/验证/测试分割。DO NOT USE FOR: 高级数据管道优化；流式传输大型数据集；非图像模态。INVOKES: 文件系统工具（列出目录、检查结构），数据加载管道的代码生成。'
---

# Keras 图像数据加载

## 决策流程

| 场景 | 推荐方法 |
|------|----------|
| 小数据集（<10GB），简单数据增强 | 使用 `image_dataset_from_directory` 进行基本预处理 |
| 大数据集，需要缓存/预取 | 使用 `image_dataset_from_directory` + cache + prefetch |
| 需要自定义预处理管道 | 使用 `tf.data.Dataset` 从文件路径和 `map` 函数创建 |
| 从云存储流式传输 | 使用 `tf.io.gfile` 或云特定库 |

## 快速参考

### 标准图像分类设置
```python
# 目录结构：
# data/
#   train/
#     class1/
#     class2/
#   val/
#     class1/
#     class2/

train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data/train',
    labels='inferred',
    label_mode='categorical',  # 'binary' 或 'categorical'
    batch_size=32,
    image_size=(224, 224),
    shuffle=True
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data/val',
    labels='inferred',
    label_mode='categorical',
    batch_size=32,
    image_size=(224, 224),
    shuffle=False
)
```

### 性能优化
```python
# 缓存、打乱和预取以提高性能
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
```

### 常见预处理
```python
# 将像素值归一化到 [0, 1]
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))

# 数据增强
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal'),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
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

### 2. 加载训练数据集

使用 `image_dataset_from_directory` 并设置适当的参数：
- `labels='inferred'` 从文件夹名称推断标签
- `label_mode` 根据输出层选择（binary/categorical）
- `batch_size` 根据 GPU 内存选择
- `image_size` 匹配模型的输入尺寸

### 3. 加载验证/测试数据集

对验证和测试集重复相同操作，设置 `shuffle=False`。

### 4. 应用预处理

- 归一化像素值（通常 `/255.0`）
- 仅对训练数据应用数据增强
- 使用 `cache()` 和 `prefetch()` 提高性能

### 5. 验证数据

检查批次形状和标签以确保正确加载。

## 质量检查

- [ ] 目录结构与预期格式匹配
- [ ] 所有图像加载无错误（无损坏文件）
- [ ] 批次形状正确：`(batch_size, height, width, channels)`
- [ ] 标签数量与预期类别数匹配
- [ ] 训练/验证分割适当（通常为 80/20）
- [ ] 应用了性能优化（cache/prefetch）

## 常见陷阱

**类别不平衡：** 在 `model.fit()` 中使用 `class_weight` 或过采样。

**内存问题：** 减少 `batch_size` 或更积极地使用 `prefetch`。

**错误的标签模式：** 对于 2 个类别使用 `binary`（配合 sigmoid 输出），对于 >2 个类别使用 `categorical`（配合 softmax）。

**数据泄露：** 永远不要从测试数据应用数据增强或归一化统计信息。

## 示例：完整管道

```python
import tensorflow as tf

# 加载数据集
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

# 训练模型
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=(224, 224, 3)),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_ds, validation_data=val_ds, epochs=10)
```