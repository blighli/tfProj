---
name: keras-training-pipeline
description: '**WORKFLOW SKILL** — Keras/TensorFlow 模型的完整训练、评估和保存工作流程。USE FOR: 训练图像分类模型；监控训练过程；保存和加载模型；超参数调优。DO NOT USE FOR: 分布式训练；自定义训练循环；非 Keras 框架。INVOKES: 代码生成用于模型训练、评估、保存、加载和可视化。'
---

# Keras 训练管道

## 决策流程

| 场景 | 推荐方法 |
|------|----------|
| 快速训练和评估 | 基础 `model.fit()` + 简单回调 |
| 需要早停和学习率调度 | EarlyStopping + ReduceLROnPlateau |
| 大数据集，需要性能优化 | 数据管道优化 + 模型检查点 |
| 需要详细监控 | TensorBoard + 自定义回调 |
| 超参数调优 | Keras Tuner 或手动网格搜索 |

## 快速参考

### 基础训练流程
```python
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    train_ds,
    epochs=10,
    validation_data=val_ds
)
```

### 使用回调
```python
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-7
    ),
    keras.callbacks.ModelCheckpoint(
        'best_model.h5',
        monitor='val_accuracy',
        save_best_only=True
    )
]

history = model.fit(
    train_ds,
    epochs=50,
    validation_data=val_ds,
    callbacks=callbacks
)
```

### TensorBoard
```python
import datetime

log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = keras.callbacks.TensorBoard(
    log_dir=log_dir,
    histogram_freq=1
)

history = model.fit(
    train_ds,
    epochs=10,
    validation_data=val_ds,
    callbacks=[tensorboard_callback]
)
# 运行: tensorboard --logdir logs/fit
```

## 工作流程

### 1. 准备数据

确保数据已预处理并创建数据管道：
- 归一化像素值
- 创建 train/val/test 分割
- 使用 `cache()` 和 `prefetch()` 优化性能

### 2. 编译模型

配置训练参数：
- 选择优化器（Adam、SGD 等）
- 选择损失函数（根据任务类型）
- 选择评估指标

### 3. 定义回调

根据需求选择回调：
- **EarlyStopping**：防止过拟合
- **ReduceLROnPlateau**：动态调整学习率
- **ModelCheckpoint**：保存最佳模型
- **TensorBoard**：可视化训练过程

### 4. 训练模型

使用 `model.fit()` 开始训练，监控训练过程。

### 5. 评估模型

使用测试集评估最终性能：
```python
test_loss, test_accuracy = model.evaluate(test_ds)
```

### 6. 保存模型

保存完整模型或仅保存权重：
```python
model.save('my_model.h5')  # 保存完整模型
model.save_weights('weights.h5')  # 仅保存权重
```

### 7. 加载模型

加载保存的模型：
```python
loaded_model = keras.models.load_model('my_model.h5')
```

## 质量检查

- [ ] 训练/验证损失下降
- [ ] 训练/验证准确率提升
- [ ] 无严重过拟合（训练/验证曲线接近）
- [ ] 早停在合适的轮次触发
- [ ] 测试集性能与验证集接近
- [ ] 模型文件成功保存
- [ ] 加载的模型能正确预测

## 常见陷阱

**过拟合：** 添加 Dropout、数据增强、早停，或减少模型复杂度。

**欠拟合：** 增加模型复杂度、训练更多轮次，或减少正则化。

**学习率不当：** 太高导致不收敛，太低导致训练缓慢。使用 ReduceLROnPlateau。

**数据泄漏：** 确保验证/测试集从未用于训练或超参数调优。

**损失函数不匹配：** 
- 多分类：`categorical_crossentropy` 或 `sparse_categorical_crossentropy`
- 二分类：`binary_crossentropy`
- 回归：`mse`、`mae`

**忘记重置模型：** 多次训练同一模型时，重新创建模型实例。

## 示例：完整训练管道

```python
import tensorflow as tf
from tensorflow import keras
import datetime

# 1. 准备数据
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
test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    'data/test',
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

# 性能优化
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

# 归一化
normalization_layer = tf.keras.layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

# 2. 构建模型
model = keras.Sequential([
    keras.layers.Conv2D(32, 3, activation='relu', input_shape=(224, 224, 3)),
    keras.layers.MaxPooling2D(),
    keras.layers.Conv2D(64, 3, activation='relu'),
    keras.layers.MaxPooling2D(),
    keras.layers.Flatten(),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(num_classes, activation='softmax')
])

# 3. 编译模型
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# 4. 定义回调
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tensorboard_callback = keras.callbacks.TensorBoard(
    log_dir=log_dir,
    histogram_freq=1
)

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-7
    ),
    keras.callbacks.ModelCheckpoint(
        'best_model.h5',
        monitor='val_accuracy',
        save_best_only=True
    ),
    tensorboard_callback
]

# 5. 训练模型
history = model.fit(
    train_ds,
    epochs=50,
    validation_data=val_ds,
    callbacks=callbacks
)

# 6. 评估模型
test_loss, test_accuracy = model.evaluate(test_ds)
print(f"测试损失: {test_loss:.4f}")
print(f"测试准确率: {test_accuracy:.4f}")

# 7. 保存模型
model.save('final_model.h5')
print("模型已保存")

# 8. 加载模型（如需）
# loaded_model = keras.models.load_model('final_model.h5')

# 9. 可视化训练历史
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='训练准确率')
plt.plot(history.history['val_accuracy'], label='验证准确率')
plt.legend()
plt.title('准确率')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='训练损失')
plt.plot(history.history['val_loss'], label='验证损失')
plt.legend()
plt.title('损失')

plt.show()
```

## 回调参考

| 回调 | 参数 | 用途 |
|------|------|------|
| EarlyStopping | monitor, patience, restore_best_weights | 防止过拟合 |
| ReduceLROnPlateau | monitor, factor, patience, min_lr | 动态调整学习率 |
| ModelCheckpoint | filepath, monitor, save_best_only | 保存最佳模型 |
| TensorBoard | log_dir, histogram_freq | 可视化训练过程 |
| CSVLogger | filename | 保存训练日志 |
| LearningRateScheduler | schedule | 自定义学习率调度 |

## 可视化训练历史

```python
import matplotlib.pyplot as plt

# 准确率曲线
plt.plot(history.history['accuracy'], label='训练准确率')
plt.plot(history.history['val_accuracy'], label='验证准确率')
plt.legend()
plt.show()

# 损失曲线
plt.plot(history.history['loss'], label='训练损失')
plt.plot(history.history['val_loss'], label='验证损失')
plt.legend()
plt.show()
```