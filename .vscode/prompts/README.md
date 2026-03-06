# TensorFlow/Keras & PyTorch 深度学习 Skills

这个项目包含了完整的深度学习工作流程 skills，涵盖数据加载、模型架构和训练管道。

## 📁 Skills 结构

```
.vscode/prompts/
├── keras-image-data-loading/          # Keras 图像数据加载
├── keras-model-architecture/          # Keras 模型架构选择
├── keras-training-pipeline/           # Keras 训练管道
├── pytorch-data-loading/              # PyTorch 图像数据加载
├── pytorch-model-architecture/        # PyTorch 模型架构选择
└── pytorch-training-pipeline/         # PyTorch 训练管道
```

## 🚀 使用方法

### 在 VSCode 中使用

1. **打开项目**：确保当前在包含 `.vscode/prompts/` 的项目中
2. **启动 Copilot Chat**：按 `Ctrl+Alt+I` 或点击 Copilot 图标
3. **使用 Skills**：在聊天中输入以下命令：

```bash
# 使用 Keras 数据加载 skill
使用 keras-image-data-loading 技能加载我的图像数据

# 使用 PyTorch 模型架构 skill
使用 pytorch-model-architecture 技能为我的项目选择模型

# 使用训练管道 skill
使用 keras-training-pipeline 技能训练我的模型
```

### Skills 功能概述

#### 🔍 数据加载 Skills
- **keras-image-data-loading**: 使用 Keras/TensorFlow 加载图像数据
- **pytorch-data-loading**: 使用 PyTorch 加载图像数据
- 包含数据变换、批处理、性能优化等完整流程

#### 🏗️ 模型架构 Skills
- **keras-model-architecture**: 选择和构建 Keras 模型架构
- **pytorch-model-architecture**: 选择和构建 PyTorch 模型架构
- 支持迁移学习、自定义 CNN、预训练模型微调

#### 🎯 训练管道 Skills
- **keras-training-pipeline**: 完整的 Keras 训练流程
- **pytorch-training-pipeline**: 完整的 PyTorch 训练流程
- 包含早停、学习率调度、模型保存、TensorBoard 监控

## 📋 每个 Skill 的特点

### 数据加载 Skills
- ✅ 决策流程表：根据数据集大小选择最佳方法
- ✅ 快速参考代码：标准设置和性能优化
- ✅ 完整工作流程：从目录验证到数据检查
- ✅ 质量检查清单和常见陷阱

### 模型架构 Skills
- ✅ 决策流程表：根据场景选择合适架构
- ✅ 快速参考代码：简单 CNN、迁移学习、微调
- ✅ 完整工作流程：从选择到编译的步骤
- ✅ 预训练模型选择指南

### 训练管道 Skills
- ✅ 决策流程表：根据需求选择训练配置
- ✅ 快速参考代码：基础训练、回调、TensorBoard
- ✅ 完整工作流程：从准备到模型保存
- ✅ 优化器和调度器参考表

## 🔧 自定义和扩展

### 修改现有 Skills
1. 编辑 `.vscode/prompts/[skill-name]/SKILL.md` 文件
2. 更新描述、决策流程或代码示例
3. 保存后即可在 Copilot Chat 中使用

### 添加新 Skills
1. 在 `.vscode/prompts/` 下创建新目录
2. 创建 `SKILL.md` 文件，遵循现有格式
3. 重启 VSCode 或重新加载窗口

## 📚 版本控制

这些 skills 文件已包含在项目中，可以：
- ✅ 通过 Git 进行版本控制
- ✅ 在团队成员间共享
- ✅ 随项目一起部署和维护

## 🎯 适用场景

- **快速原型设计**：使用 skills 快速搭建深度学习项目
- **学习和教学**：作为深度学习工作流程的参考
- **团队协作**：统一团队的深度学习开发规范
- **项目模板**：作为新项目的起点

## 🤝 贡献

欢迎提交 Issues 和 Pull Requests 来改进这些 skills！

---

**注意**：这些 skills 需要 GitHub Copilot Chat 扩展支持，并且需要在包含 `.vscode/prompts/` 的项目中才能使用。