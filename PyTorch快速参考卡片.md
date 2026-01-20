# PyTorch 快速参考卡片 🚀

> 最常用的 PyTorch 函数和方法速查表
> 
> 随时查阅，快速上手！

---

## 📌 张量创建 (最常用)

```python
# 从数据创建
x = torch.tensor([1, 2, 3])
x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)

# 特殊值张量
zeros = torch.zeros(2, 3)          # 全零
ones = torch.ones(2, 3)            # 全一
eye = torch.eye(3)                  # 单位矩阵

# 随机张量
rand = torch.rand(2, 3)            # [0,1)均匀分布
randn = torch.randn(2, 3)          # 标准正态分布

# 序列
seq = torch.arange(0, 10, 2)       # [0,2,4,6,8]
lin = torch.linspace(0, 10, 5)     # [0, 2.5, 5, 7.5, 10]
```

---

## 📌 张量形状操作 (必会)

```python
x = torch.arange(12)

# 改变形状
y = x.view(3, 4)                   # 3x4 (要求内存连续)
z = x.reshape(3, 4)                # 3x4 (自动处理内存)

# 维度操作
x = x.unsqueeze(0)                 # 增加维度: (12,) -> (1, 12)
x = x.squeeze()                    # 压缩维度: (1, 12) -> (12,)

# 转置和重排
x = torch.rand(2, 3, 4)
y = x.transpose(0, 2)              # 交换维度0和2
z = x.permute(2, 0, 1)             # 重排所有维度

# 拼接
a = torch.tensor([[1, 2]])
b = torch.tensor([[3, 4]])
c = torch.cat([a, b], dim=0)       # 垂直拼接
d = torch.stack([a, b], dim=0)     # 堆叠(新增维度)
```

---

## 📌 数学运算 (核心)

```python
# 基础运算
z = x + y          # 或 torch.add(x, y)
z = x - y          # 或 torch.sub(x, y)
z = x * y          # 逐元素乘法
z = x / y          # 逐元素除法

# 矩阵乘法
z = x @ y          # 或 torch.matmul(x, y)  推荐
z = torch.mm(x, y) # 仅2D矩阵

# 统计
total = x.sum()                    # 求和
avg = x.mean()                     # 平均
max_val, max_idx = x.max(dim=0)    # 最大值和索引
```

---

## 📌 神经网络层 (常用)

```python
import torch.nn as nn

# 全连接层
fc = nn.Linear(in_features=10, out_features=5)

# 卷积层
conv = nn.Conv2d(in_channels=3, out_channels=64, 
                 kernel_size=3, stride=1, padding=1)

# 池化层
pool = nn.MaxPool2d(kernel_size=2, stride=2)
avgpool = nn.AvgPool2d(kernel_size=2)

# 归一化
bn = nn.BatchNorm2d(num_features=64)

# Dropout
dropout = nn.Dropout(p=0.5)

# 激活函数
relu = nn.ReLU()
sigmoid = nn.Sigmoid()
softmax = nn.Softmax(dim=1)
```

---

## 📌 模型定义 (标准模板)

```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        # 定义层
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # 定义前向传播
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 创建模型
model = MyModel()
```

---

## 📌 损失函数 (选择指南)

```python
import torch.nn as nn

# 回归任务
criterion = nn.MSELoss()           # 均方误差

# 多分类 (最常用)
criterion = nn.CrossEntropyLoss()  # 包含softmax，输入无需softmax

# 二分类
criterion = nn.BCELoss()           # 输入需先经过sigmoid
criterion = nn.BCEWithLogitsLoss() # 包含sigmoid，更稳定

# 自定义
criterion = nn.NLLLoss()           # 配合LogSoftmax使用
```

---

## 📌 优化器 (推荐)

```python
import torch.optim as optim

# Adam (推荐，最常用)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# SGD (基础)
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

# RMSprop
optimizer = optim.RMSprop(model.parameters(), lr=0.01)

# 学习率调度
from torch.optim.lr_scheduler import StepLR
scheduler = StepLR(optimizer, step_size=10, gamma=0.1)
```

---

## 📌 数据加载 (标准流程)

```python
from torch.utils.data import Dataset, DataLoader

# 1. 定义数据集
class MyDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# 2. 创建数据加载器
dataset = MyDataset(data, labels)
loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)

# 3. 迭代使用
for batch_data, batch_labels in loader:
    # 训练代码
    pass
```

---

## 📌 完整训练循环 (核心模板)

```python
# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 模型、损失函数、优化器
model = MyModel().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练循环
for epoch in range(num_epochs):
    model.train()  # 训练模式
    
    for data, target in train_loader:
        # 数据移到设备
        data, target = data.to(device), target.to(device)
        
        # 1. 清零梯度
        optimizer.zero_grad()
        
        # 2. 前向传播
        output = model(data)
        
        # 3. 计算损失
        loss = criterion(output, target)
        
        # 4. 反向传播
        loss.backward()
        
        # 5. 更新参数
        optimizer.step()
    
    print(f'Epoch {epoch}: Loss = {loss.item():.4f}')
```

---

## 📌 模型评估 (标准模板)

```python
model.eval()  # 评估模式
correct = 0
total = 0

with torch.no_grad():  # 不计算梯度
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)

accuracy = correct / total
print(f'Accuracy: {accuracy:.2%}')
```

---

## 📌 模型保存/加载

```python
# 保存模型参数 (推荐)
torch.save(model.state_dict(), 'model.pth')

# 加载模型参数
model = MyModel()
model.load_state_dict(torch.load('model.pth'))
model.eval()

# 保存完整检查点
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
}, 'checkpoint.pth')

# 加载检查点
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
epoch = checkpoint['epoch']
loss = checkpoint['loss']
```

---

## 📌 自动微分 (核心概念)

```python
# 标记需要梯度
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

# 前向传播
y = x ** 2
z = y.sum()

# 反向传播
z.backward()

# 访问梯度
print(x.grad)  # dz/dx

# 禁用梯度计算 (推理时)
with torch.no_grad():
    y = model(x)

# 清零梯度
optimizer.zero_grad()  # 或 x.grad.zero_()

# 分离计算图
y = x.detach()  # y不需要梯度
```

---

## 📌 GPU 使用

```python
# 检查GPU可用性
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# 将模型移到GPU
model = model.to(device)

# 将数据移到GPU
data = data.to(device)

# 或者
model = model.cuda()
data = data.cuda()

# 移回CPU
model = model.cpu()
data = data.cpu()
```

---

## 📌 常用工具函数

```python
# 类型转换
x = x.float()          # 转为float32
x = x.long()           # 转为int64
x = x.type(torch.int)  # 指定类型

# Python数值提取
value = tensor.item()  # 标量张量 -> Python数值
lst = tensor.tolist()  # 张量 -> Python列表

# NumPy互转
arr = tensor.numpy()           # 张量 -> NumPy (共享内存)
tensor = torch.from_numpy(arr) # NumPy -> 张量 (共享内存)

# 克隆
y = x.clone()          # 深拷贝

# 内存连续
y = x.contiguous()     # 确保内存连续
```

---

## 📌 调试技巧

```python
# 查看张量信息
print(x.shape)         # 形状
print(x.dtype)         # 数据类型
print(x.device)        # 设备
print(x.requires_grad) # 是否需要梯度

# 查看模型信息
print(model)           # 模型结构
for name, param in model.named_parameters():
    print(name, param.shape)

# 梯度检查
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f'{name}: grad_norm = {param.grad.norm().item():.4f}')
```

---

## 📌 常见错误速查

| 错误信息 | 原因 | 解决方案 |
|---------|------|---------|
| RuntimeError: expected scalar type Float but found Double | 类型不匹配 | 使用 `.float()` 转换 |
| RuntimeError: size mismatch | 形状不匹配 | 检查 `.shape` |
| RuntimeError: CUDA out of memory | GPU内存不足 | 减小batch_size |
| RuntimeError: view size is not compatible | view失败 | 使用 `.reshape()` 或 `.contiguous().view()` |
| RuntimeError: Trying to backward through the graph a second time | 重复反向传播 | 设置 `retain_graph=True` |

---

## 📌 性能优化技巧

```python
# 1. 使用批量操作代替循环
# ❌ 慢
for i in range(batch_size):
    result[i] = model(data[i])

# ✅ 快
result = model(data)  # 批量处理

# 2. 固定随机种子
torch.manual_seed(42)
torch.cuda.manual_seed(42)

# 3. 设置cudnn
torch.backends.cudnn.benchmark = True  # 自动寻找最优算法

# 4. 梯度累积 (节省内存)
for i, (data, target) in enumerate(train_loader):
    output = model(data)
    loss = criterion(output, target) / accumulation_steps
    loss.backward()
    
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()

# 5. 混合精度训练
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

with autocast():
    output = model(data)
    loss = criterion(output, target)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

## 📌 学习路径建议

```
第1阶段: 张量基础 (1-2天)
├── 张量创建
├── 形状操作
└── 数学运算

第2阶段: 神经网络 (3-5天)
├── 模型定义
├── 层的使用
└── 前向传播

第3阶段: 训练流程 (5-7天)
├── 损失函数
├── 优化器
├── 训练循环
└── 模型评估

第4阶段: 数据处理 (3-4天)
├── Dataset
├── DataLoader
└── 数据增强

第5阶段: 高级特性 (7-10天)
├── GPU加速
├── 模型保存/加载
├── 学习率调度
└── 性能优化

第6阶段: 实战项目 (持续)
└── 完整项目实践
```

---

## 📌 推荐资源

### 文档
- 📖 **PyTorch官方文档**: https://pytorch.org/docs/
- 📖 **本项目函数说明**: `PyTorch常用函数方法说明.md`

### 教程
- 📚 **本项目教程文件**: 按1-X, 2-X顺序学习
- 📚 **详细注释示例**: `2-1,张量数据结构.py`

### 工具
- 🛠️ **批量注释工具**: `add_comments_batch.py`
- 🛠️ **TensorBoard**: 可视化训练过程

---

## 💡 实用Tips

1. **模型调试**: 先用小数据集测试
2. **学习率**: 从0.001开始尝试
3. **Batch Size**: GPU显存允许情况下尽量大
4. **Epoch数**: 观察loss曲线决定
5. **保存模型**: 经常保存检查点
6. **代码规范**: 保持代码整洁和注释
7. **版本控制**: 使用Git管理代码
8. **实验记录**: 记录超参数和结果

---

## 🎯 核心记忆点

```python
# 三步走
1. model.train() / model.eval()    # 模式切换
2. optimizer.zero_grad()           # 清零梯度
3. loss.backward()                 # 反向传播
   optimizer.step()                # 更新参数

# 四要素
1. 模型 (nn.Module)
2. 损失函数 (Criterion)
3. 优化器 (Optimizer)
4. 数据加载器 (DataLoader)

# 五个注意
1. .to(device) - 别忘了移到GPU
2. .train() / .eval() - 模式要切换
3. with torch.no_grad() - 评估时禁用梯度
4. requires_grad=True - 需要梯度的要标记
5. model.state_dict() - 保存用这个
```

---

**🎓 随时查阅，快速上手！**

**📅 最后更新**: 2026-01-20

**💾 建议**: 打印或保存此卡片，随时查阅
