# TFProj - 深度学习项目模板

这个项目是一个完整的深度学习项目模板，包含了 TensorFlow/Keras 和 PyTorch 的完整工作流程 skills。

## 📦 项目结构

```
tfProj/
├── .git/                          # Git 版本控制
├── .vscode/
│   └── prompts/                   # 深度学习 Skills
│       ├── README.md             # Skills 使用说明
│       ├── keras-image-data-loading/
│       ├── keras-model-architecture/
│       ├── keras-training-pipeline/
│       ├── pytorch-data-loading/
│       ├── pytorch-model-architecture/
│       └── pytorch-training-pipeline/
├── .venv/                        # Python 虚拟环境
├── main.py                       # 主程序文件
├── pyproject.toml                # 项目配置
├── uv.lock                       # 依赖锁定文件
└── README.md                     # 项目说明
```

## 🚀 快速开始

### 1. 环境设置

```bash
# 激活虚拟环境
.venv\Scripts\activate  # Windows
# 或
source .venv/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt
# 或使用 uv
uv sync
```

### 2. 使用 Skills

在 VSCode 中打开项目后，可以在 Copilot Chat 中使用以下命令：

```bash
# 数据加载
使用 keras-image-data-loading 技能加载我的图像数据
使用 pytorch-data-loading 技能准备数据

# 模型构建
使用 keras-model-architecture 技能选择模型架构
使用 pytorch-model-architecture 技能构建模型

# 训练
使用 keras-training-pipeline 技能训练模型
使用 pytorch-training-pipeline 技能开始训练
```

### 3. 运行示例

```bash
python main.py
```

## 📚 Skills 详细说明

### 🔍 数据加载 Skills

| Skill | 框架 | 功能 |
|-------|------|------|
| `keras-image-data-loading` | Keras/TensorFlow | 图像数据加载和预处理 |
| `pytorch-data-loading` | PyTorch | 图像数据加载和变换 |

**主要特性：**
- 自动目录结构识别
- 数据增强和预处理
- 性能优化（缓存、预取、多进程）
- 批处理和数据分割

### 🏗️ 模型架构 Skills

| Skill | 框架 | 功能 |
|-------|------|------|
| `keras-model-architecture` | Keras/TensorFlow | 模型架构选择和构建 |
| `pytorch-model-architecture` | PyTorch | 模型架构选择和构建 |

**主要特性：**
- 简单 CNN 架构
- 迁移学习和预训练模型
- 模型微调策略
- 架构选择决策指南

### 🎯 训练管道 Skills

| Skill | 框架 | 功能 |
|-------|------|------|
| `keras-training-pipeline` | Keras/TensorFlow | 完整训练流程 |
| `pytorch-training-pipeline` | PyTorch | 完整训练流程 |

**主要特性：**
- 训练循环和验证
- 回调函数（早停、学习率调度、检查点）
- TensorBoard 监控
- 模型保存和加载

## 🔧 自定义 Skills

### 修改现有 Skills
1. 编辑 `.vscode/prompts/[skill-name]/SKILL.md`
2. 更新内容后保存
3. 在 Copilot Chat 中重新加载

### 添加新 Skills
1. 在 `.vscode/prompts/` 下创建新目录
2. 添加 `SKILL.md` 文件
3. 遵循现有的格式和结构

## 📋 使用技巧

### 在 Copilot Chat 中
- 使用中文提问：`"使用 keras 技能训练我的模型"`
- 具体问题：`"如何使用迁移学习？"`
- 代码生成：`"生成数据加载代码"`

### 最佳实践
- 先使用数据加载 skill 准备数据
- 然后使用模型架构 skill 选择模型
- 最后使用训练管道 skill 进行训练
- 根据项目需求组合使用不同框架的 skills

## 🤝 贡献

欢迎提交 Issues 和 Pull Requests！

### 贡献 Skills
1. Fork 项目
2. 在 `.vscode/prompts/` 下添加新 skill
3. 提交 Pull Request

### 改进现有 Skills
1. 编辑相应的 `SKILL.md` 文件
2. 添加更多示例或改进说明
3. 测试并提交

## 📄 许可证

MIT License - 详见 LICENSE 文件

---

**提示**：确保您的 VSCode 已安装 GitHub Copilot Chat 扩展，并且项目包含 `.vscode/prompts/` 目录。