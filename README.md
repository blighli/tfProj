# tfProj

一个结合 TensorFlow/Keras 和 PyTorch 的深度学习项目示例。

## 📁 项目结构

```
tfProj/
├── main.py              # Keras MNIST 训练示例
├── pytorch_model.py     # PyTorch 模型架构示例
├── pyproject.toml       # 项目依赖
└── README.md           # 项目说明
```

## 🚀 使用方法

### TensorFlow/Keras 示例

运行 MNIST 手写数字识别：

```bash
uv run python main.py
```

### PyTorch 模型架构示例

运行 PyTorch 迁移学习模型创建：

```bash
uv run python pytorch_model.py
```

## 📚 包含的 Skills

项目包含完整的深度学习工作流程 skills：

- **Keras Skills**: 图像数据加载、模型架构、训练管道
- **PyTorch Skills**: 图像数据加载、模型架构、训练管道

Skills 位于 `.vscode/prompts/` 目录中，可在 VSCode Copilot Chat 中使用。

## 🛠️ 安装依赖

```bash
uv sync
```

## 📖 学习资源

- [TensorFlow/Keras 官方文档](https://www.tensorflow.org/)
- [PyTorch 官方文档](https://pytorch.org/)
- [深度学习最佳实践](https://pytorch.org/tutorials/)