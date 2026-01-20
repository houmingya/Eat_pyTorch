# PyTorch 常用函数和方法详细说明文档

> 本文档为PyTorch学习教程项目提供常用函数和方法的中文说明
> 
> 项目：eat_pytorch_in_20_days
> 
> 更新日期：2026-01-20

---

## 目录

- [1. 张量创建与初始化](#1-张量创建与初始化)
- [2. 张量形状操作](#2-张量形状操作)
- [3. 张量数学运算](#3-张量数学运算)
- [4. 神经网络层](#4-神经网络层)
- [5. 损失函数](#5-损失函数)
- [6. 优化器](#6-优化器)
- [7. 数据加载](#7-数据加载)
- [8. 自动微分](#8-自动微分)
- [9. 模型操作](#9-模型操作)
- [10. 工具函数](#10-工具函数)

---

## 1. 张量创建与初始化

### `torch.tensor(data, dtype=None, device=None, requires_grad=False)`
**功能**: 根据数据创建张量

**参数**:
- `data`: Python列表、NumPy数组或其他可转换的数据
- `dtype`: 数据类型 (如 torch.float32, torch.int64)
- `device`: 设备位置 ('cpu' 或 'cuda')
- `requires_grad`: 是否需要计算梯度

**示例**:
```python
x = torch.tensor([1, 2, 3])                    # 创建整数张量
y = torch.tensor([1.0, 2.0], dtype=torch.float64)  # 指定数据类型
z = torch.tensor([[1, 2], [3, 4]], requires_grad=True)  # 需要梯度
```

---

### `torch.zeros(*size, dtype=None, device=None)`
**功能**: 创建全零张量

**参数**:
- `*size`: 张量的形状，可以是多个整数参数或一个元组

**示例**:
```python
x = torch.zeros(2, 3)        # 创建2x3的全零张量
y = torch.zeros((4, 5))      # 也可以使用元组
```

---

### `torch.ones(*size, dtype=None, device=None)`
**功能**: 创建全一张量

**示例**:
```python
x = torch.ones(3, 4)         # 创建3x4的全一张量
```

---

### `torch.rand(*size, dtype=None, device=None)`
**功能**: 创建0-1均匀分布的随机张量

**示例**:
```python
x = torch.rand(2, 3)         # 创建2x3的随机张量，值在[0,1)之间
```

---

### `torch.randn(*size, dtype=None, device=None)`
**功能**: 创建标准正态分布(均值0，标准差1)的随机张量

**示例**:
```python
x = torch.randn(2, 3)        # 创建2x3的正态分布随机张量
```

---

### `torch.arange(start=0, end, step=1)`
**功能**: 创建等差数列张量

**参数**:
- `start`: 起始值（默认0）
- `end`: 结束值（不包含）
- `step`: 步长（默认1）

**示例**:
```python
x = torch.arange(10)         # 创建 [0,1,2,...,9]
y = torch.arange(1, 10, 2)   # 创建 [1,3,5,7,9]
```

---

### `torch.linspace(start, end, steps)`
**功能**: 创建线性间隔的张量

**参数**:
- `start`: 起始值
- `end`: 结束值（包含）
- `steps`: 总共的元素个数

**示例**:
```python
x = torch.linspace(0, 10, 5)  # 创建 [0, 2.5, 5, 7.5, 10]
```

---

### `torch.eye(n, m=None)`
**功能**: 创建单位矩阵

**参数**:
- `n`: 行数
- `m`: 列数（默认等于n）

**示例**:
```python
x = torch.eye(3)             # 创建3x3单位矩阵
```

---

## 2. 张量形状操作

### `.view(*shape)`
**功能**: 改变张量形状（返回视图，要求内存连续）

**参数**:
- `*shape`: 新的形状，可以使用-1让程序自动推断

**注意**: 要求原张量在内存中是连续的，否则需要先调用`.contiguous()`

**示例**:
```python
x = torch.arange(12)
y = x.view(3, 4)             # 将12个元素reshape为3x4
z = x.view(2, -1)            # 2行，列数自动推断为6
```

---

### `.reshape(*shape)`
**功能**: 改变张量形状（自动处理内存不连续的情况）

**与view的区别**: reshape在必要时会复制数据，保证操作成功

**示例**:
```python
x = torch.arange(12).view(3, 4)
y = x.t()                    # 转置后内存不连续
z = y.reshape(2, 6)          # 可以成功执行
```

---

### `.transpose(dim0, dim1)`
**功能**: 转置指定的两个维度

**参数**:
- `dim0`: 第一个维度
- `dim1`: 第二个维度

**示例**:
```python
x = torch.rand(2, 3, 4)
y = x.transpose(0, 2)        # 交换第0和第2维，形状变为(4, 3, 2)
```

---

### `.t()`
**功能**: 2D张量的转置（仅适用于2维张量）

**示例**:
```python
x = torch.tensor([[1, 2], [3, 4]])
y = x.t()                    # 转置
```

---

### `.permute(*dims)`
**功能**: 重新排列所有维度

**参数**:
- `*dims`: 新的维度顺序

**示例**:
```python
x = torch.rand(2, 3, 4)
y = x.permute(2, 0, 1)       # 重排维度，形状变为(4, 2, 3)
```

---

### `.squeeze(dim=None)`
**功能**: 压缩维度为1的维度

**参数**:
- `dim`: 指定维度（不指定则压缩所有为1的维度）

**示例**:
```python
x = torch.zeros(1, 2, 1, 3)
y = x.squeeze()              # 形状变为(2, 3)
z = x.squeeze(0)             # 只压缩第0维，形状变为(2, 1, 3)
```

---

### `.unsqueeze(dim)`
**功能**: 在指定位置增加维度

**参数**:
- `dim`: 要插入维度的位置

**示例**:
```python
x = torch.tensor([1, 2, 3])  # 形状(3,)
y = x.unsqueeze(0)           # 形状变为(1, 3)
z = x.unsqueeze(1)           # 形状变为(3, 1)
```

---

### `torch.cat(tensors, dim=0)`
**功能**: 沿指定维度拼接张量

**参数**:
- `tensors`: 张量列表
- `dim`: 拼接的维度

**示例**:
```python
x = torch.tensor([[1, 2]])
y = torch.tensor([[3, 4]])
z = torch.cat([x, y], dim=0)  # 沿行拼接，结果 [[1,2],[3,4]]
```

---

### `torch.stack(tensors, dim=0)`
**功能**: 沿新维度堆叠张量

**参数**:
- `tensors`: 张量列表（形状必须相同）
- `dim`: 插入新维度的位置

**示例**:
```python
x = torch.tensor([1, 2])
y = torch.tensor([3, 4])
z = torch.stack([x, y], dim=0)  # 结果形状(2, 2): [[1,2],[3,4]]
```

---

## 3. 张量数学运算

### `torch.add(input, other)` 或 `input + other`
**功能**: 张量加法（支持广播）

**示例**:
```python
x = torch.tensor([1, 2, 3])
y = torch.tensor([4, 5, 6])
z = torch.add(x, y)          # 或 z = x + y
```

---

### `torch.sub(input, other)` 或 `input - other`
**功能**: 张量减法

**示例**:
```python
z = torch.sub(x, y)          # 或 z = x - y
```

---

### `torch.mul(input, other)` 或 `input * other`
**功能**: 张量逐元素乘法

**示例**:
```python
z = torch.mul(x, y)          # 或 z = x * y
```

---

### `torch.matmul(input, other)` 或 `input @ other`
**功能**: 矩阵乘法（支持批量和广播）

**特点**: 自动根据输入维度选择合适的乘法方式

**示例**:
```python
# 向量点积
x = torch.tensor([1, 2, 3])
y = torch.tensor([4, 5, 6])
z = torch.matmul(x, y)       # 结果: 32

# 矩阵乘法
A = torch.rand(2, 3)
B = torch.rand(3, 4)
C = torch.matmul(A, B)       # 结果形状: (2, 4)
```

---

### `torch.mm(mat1, mat2)`
**功能**: 矩阵乘法（仅适用于2D矩阵）

**示例**:
```python
A = torch.rand(2, 3)
B = torch.rand(3, 4)
C = torch.mm(A, B)           # 结果形状: (2, 4)
```

---

### `torch.bmm(batch1, batch2)`
**功能**: 批量矩阵乘法（适用于3D张量）

**示例**:
```python
batch1 = torch.rand(10, 3, 4)
batch2 = torch.rand(10, 4, 5)
result = torch.bmm(batch1, batch2)  # 结果形状: (10, 3, 5)
```

---

### `.sum(dim=None, keepdim=False)`
**功能**: 求和

**参数**:
- `dim`: 指定维度（不指定则对所有元素求和）
- `keepdim`: 是否保持维度

**示例**:
```python
x = torch.tensor([[1, 2], [3, 4]])
total = x.sum()              # 结果: 10
col_sum = x.sum(dim=0)       # 按列求和: [4, 6]
```

---

### `.mean(dim=None, keepdim=False)`
**功能**: 求平均值

**示例**:
```python
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
avg = x.mean()               # 结果: 2.5
```

---

### `.max(dim=None, keepdim=False)`
**功能**: 求最大值

**返回**: 如果指定dim，返回(最大值, 索引)元组

**示例**:
```python
x = torch.tensor([[1, 2], [3, 4]])
max_val = x.max()            # 结果: 4
values, indices = x.max(dim=0)  # 按列最大值
```

---

## 4. 神经网络层

### `nn.Linear(in_features, out_features, bias=True)`
**功能**: 全连接层（线性变换）

**公式**: `y = xW^T + b`

**参数**:
- `in_features`: 输入特征数
- `out_features`: 输出特征数
- `bias`: 是否使用偏置项

**示例**:
```python
import torch.nn as nn
layer = nn.Linear(10, 5)     # 输入10维，输出5维
x = torch.rand(3, 10)        # batch_size=3
y = layer(x)                 # 输出形状: (3, 5)
```

---

### `nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0)`
**功能**: 2D卷积层

**参数**:
- `in_channels`: 输入通道数
- `out_channels`: 输出通道数（卷积核个数）
- `kernel_size`: 卷积核大小
- `stride`: 步长
- `padding`: 填充

**示例**:
```python
conv = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
x = torch.rand(1, 3, 32, 32)  # (batch, channels, height, width)
y = conv(x)                   # 输出形状: (1, 64, 32, 32)
```

---

### `nn.MaxPool2d(kernel_size, stride=None, padding=0)`
**功能**: 2D最大池化层

**作用**: 下采样，减小特征图尺寸

**示例**:
```python
pool = nn.MaxPool2d(kernel_size=2, stride=2)
x = torch.rand(1, 64, 32, 32)
y = pool(x)                   # 输出形状: (1, 64, 16, 16)
```

---

### `nn.BatchNorm2d(num_features, eps=1e-5, momentum=0.1)`
**功能**: 批归一化层

**作用**: 标准化输入，加速训练，防止梯度消失

**参数**:
- `num_features`: 输入通道数

**示例**:
```python
bn = nn.BatchNorm2d(64)
x = torch.rand(1, 64, 32, 32)
y = bn(x)
```

---

### `nn.Dropout(p=0.5, inplace=False)`
**功能**: Dropout正则化层

**作用**: 训练时随机丢弃神经元，防止过拟合

**参数**:
- `p`: 丢弃概率

**示例**:
```python
dropout = nn.Dropout(p=0.5)
x = torch.rand(10, 100)
y = dropout(x)               # 训练时约50%的元素被置0
```

---

### `nn.ReLU(inplace=False)`
**功能**: ReLU激活函数

**公式**: `ReLU(x) = max(0, x)`

**示例**:
```python
relu = nn.ReLU()
x = torch.tensor([-1, 0, 1, 2])
y = relu(x)                  # 结果: [0, 0, 1, 2]
```

---

### `nn.Sigmoid()`
**功能**: Sigmoid激活函数

**公式**: `Sigmoid(x) = 1 / (1 + e^(-x))`

**用途**: 二分类输出层

---

### `nn.Softmax(dim=None)`
**功能**: Softmax激活函数

**用途**: 多分类输出层

**示例**:
```python
softmax = nn.Softmax(dim=1)
x = torch.rand(3, 10)        # 3个样本，10类
y = softmax(x)               # 每行和为1
```

---

## 5. 损失函数

### `nn.MSELoss(reduction='mean')`
**功能**: 均方误差损失（回归任务）

**公式**: `loss = (y_pred - y_true)^2`

**示例**:
```python
criterion = nn.MSELoss()
output = torch.tensor([1.0, 2.0, 3.0])
target = torch.tensor([1.5, 2.5, 3.5])
loss = criterion(output, target)
```

---

### `nn.CrossEntropyLoss(weight=None, reduction='mean')`
**功能**: 交叉熵损失（多分类任务）

**特点**: 内部包含Softmax，输入不需要先经过Softmax

**示例**:
```python
criterion = nn.CrossEntropyLoss()
output = torch.rand(3, 5)    # 3个样本，5类，未经过softmax
target = torch.tensor([1, 0, 4])  # 类别索引
loss = criterion(output, target)
```

---

### `nn.BCELoss(weight=None, reduction='mean')`
**功能**: 二元交叉熵损失（二分类任务）

**注意**: 输入需要先经过Sigmoid

**示例**:
```python
criterion = nn.BCELoss()
output = torch.sigmoid(torch.rand(3))
target = torch.tensor([1., 0., 1.])
loss = criterion(output, target)
```

---

### `nn.BCEWithLogitsLoss()`
**功能**: 带Sigmoid的二元交叉熵损失

**优点**: 数值稳定性更好

---

### `nn.NLLLoss()`
**功能**: 负对数似然损失

**用途**: 配合LogSoftmax使用

---

## 6. 优化器

### `torch.optim.SGD(params, lr, momentum=0, weight_decay=0)`
**功能**: 随机梯度下降优化器

**参数**:
- `params`: 要优化的参数
- `lr`: 学习率
- `momentum`: 动量因子
- `weight_decay`: L2正则化系数

**示例**:
```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
```

---

### `torch.optim.Adam(params, lr=0.001, betas=(0.9, 0.999))`
**功能**: Adam优化器（推荐）

**特点**: 自适应学习率，收敛快

**示例**:
```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

---

### `torch.optim.RMSprop(params, lr=0.01, alpha=0.99)`
**功能**: RMSprop优化器

---

### 优化器使用流程

```python
# 1. 创建优化器
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 2. 训练循环
for epoch in range(num_epochs):
    for batch in data_loader:
        # 3. 清零梯度
        optimizer.zero_grad()
        
        # 4. 前向传播
        output = model(batch)
        loss = criterion(output, target)
        
        # 5. 反向传播
        loss.backward()
        
        # 6. 更新参数
        optimizer.step()
```

---

## 7. 数据加载

### `torch.utils.data.Dataset`
**功能**: 数据集抽象类

**必须实现的方法**:
- `__len__()`: 返回数据集大小
- `__getitem__(index)`: 返回单个样本

**示例**:
```python
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
```

---

### `torch.utils.data.DataLoader`
**功能**: 数据加载器，按批次迭代数据

**参数**:
- `dataset`: 数据集对象
- `batch_size`: 批次大小
- `shuffle`: 是否打乱数据
- `num_workers`: 多进程加载数据的进程数
- `drop_last`: 是否丢弃最后不完整的批次

**示例**:
```python
from torch.utils.data import DataLoader

dataset = MyDataset(data, labels)
loader = DataLoader(
    dataset, 
    batch_size=32, 
    shuffle=True, 
    num_workers=4
)

for batch_data, batch_labels in loader:
    # 处理批次数据
    pass
```

---

### `torch.utils.data.TensorDataset`
**功能**: 简单的张量数据集

**示例**:
```python
from torch.utils.data import TensorDataset, DataLoader

X = torch.rand(100, 10)
y = torch.rand(100)
dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=16)
```

---

## 8. 自动微分

### `.backward(gradient=None, retain_graph=False)`
**功能**: 反向传播计算梯度

**参数**:
- `gradient`: 梯度张量（标量时可省略）
- `retain_graph`: 是否保留计算图

**示例**:
```python
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x * 2
z = y.sum()
z.backward()        # 计算梯度
print(x.grad)       # 输出梯度
```

---

### `.grad`
**属性**: 张量的梯度

**示例**:
```python
x = torch.tensor([1.0], requires_grad=True)
y = x ** 2
y.backward()
print(x.grad)       # 输出: tensor([2.])
```

---

### `torch.no_grad()`
**功能**: 上下文管理器，临时禁用梯度计算

**用途**: 推理阶段，节省内存

**示例**:
```python
model.eval()
with torch.no_grad():
    output = model(input)
    # 此处不会计算梯度
```

---

### `requires_grad`
**属性**: 标记是否需要计算梯度

**示例**:
```python
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x * 2
print(y.requires_grad)  # True

# 设置requires_grad
x.requires_grad_(False)
```

---

### `.detach()`
**功能**: 从计算图中分离张量

**返回**: 新张量，不需要梯度

**示例**:
```python
x = torch.tensor([1.0], requires_grad=True)
y = x * 2
z = y.detach()      # z不需要梯度
```

---

## 9. 模型操作

### `nn.Module`
**功能**: 所有神经网络模块的基类

**必须实现的方法**:
- `__init__()`: 初始化方法，定义层
- `forward()`: 前向传播方法

**示例**:
```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.fc1 = nn.Linear(10, 5)
        self.fc2 = nn.Linear(5, 2)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = MyModel()
```

---

### `.train()`
**功能**: 设置模型为训练模式

**效果**: 启用Dropout和BatchNorm的训练行为

**示例**:
```python
model.train()
```

---

### `.eval()`
**功能**: 设置模型为评估模式

**效果**: 禁用Dropout，BatchNorm使用全局统计量

**示例**:
```python
model.eval()
with torch.no_grad():
    output = model(input)
```

---

### `.parameters()`
**功能**: 返回模型的所有参数（生成器）

**用途**: 传递给优化器

**示例**:
```python
for param in model.parameters():
    print(param.shape)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

---

### `.state_dict()`
**功能**: 返回模型状态字典

**内容**: 包含所有参数和缓冲区

**示例**:
```python
state = model.state_dict()
```

---

### `.load_state_dict(state_dict)`
**功能**: 加载模型状态字典

**示例**:
```python
model.load_state_dict(torch.load('model.pth'))
```

---

### `torch.save(obj, f)`
**功能**: 保存对象到文件

**常见用法**:
```python
# 保存整个模型
torch.save(model, 'model.pth')

# 保存模型参数（推荐）
torch.save(model.state_dict(), 'model_params.pth')

# 保存训练状态
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
}, 'checkpoint.pth')
```

---

### `torch.load(f, map_location=None)`
**功能**: 从文件加载对象

**示例**:
```python
# 加载整个模型
model = torch.load('model.pth')

# 加载模型参数
model = MyModel()
model.load_state_dict(torch.load('model_params.pth'))

# 加载到CPU
model.load_state_dict(torch.load('model.pth', map_location='cpu'))
```

---

## 10. 工具函数

### `.to(device)`
**功能**: 将张量或模型移动到指定设备

**示例**:
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 移动张量
x = torch.rand(3, 4).to(device)

# 移动模型
model = model.to(device)
```

---

### `.cpu()`
**功能**: 将张量或模型移动到CPU

---

### `.cuda()`
**功能**: 将张量或模型移动到GPU

---

### `torch.cuda.is_available()`
**功能**: 检查CUDA是否可用

**示例**:
```python
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
```

---

### `.item()`
**功能**: 从标量张量中提取Python数值

**示例**:
```python
x = torch.tensor([5])
value = x.item()    # 返回: 5 (Python int)
```

---

### `.tolist()`
**功能**: 将张量转换为Python列表

**示例**:
```python
x = torch.tensor([[1, 2], [3, 4]])
lst = x.tolist()    # 返回: [[1, 2], [3, 4]]
```

---

### `.numpy()`
**功能**: 将张量转换为NumPy数组

**注意**: 共享内存，修改一个会影响另一个

**示例**:
```python
x = torch.tensor([1, 2, 3])
arr = x.numpy()     # NumPy数组
```

---

### `torch.from_numpy(ndarray)`
**功能**: 从NumPy数组创建张量

**注意**: 共享内存

**示例**:
```python
import numpy as np
arr = np.array([1, 2, 3])
x = torch.from_numpy(arr)
```

---

### `.clone()`
**功能**: 克隆张量（深拷贝）

**示例**:
```python
x = torch.tensor([1, 2, 3])
y = x.clone()       # 独立的副本
```

---

### `.contiguous()`
**功能**: 返回内存连续的张量

**用途**: 某些操作（如view）要求内存连续

**示例**:
```python
x = torch.rand(3, 4)
y = x.t()           # 转置后不连续
z = y.contiguous()  # 变为连续
```

---

## 常用模式和最佳实践

### 1. 完整的训练循环

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# 1. 定义模型
model = MyModel().to(device)

# 2. 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 3. 训练循环
num_epochs = 10
for epoch in range(num_epochs):
    model.train()  # 设置为训练模式
    
    for batch_idx, (data, target) in enumerate(train_loader):
        # 将数据移到设备
        data, target = data.to(device), target.to(device)
        
        # 清零梯度
        optimizer.zero_grad()
        
        # 前向传播
        output = model(data)
        
        # 计算损失
        loss = criterion(output, target)
        
        # 反向传播
        loss.backward()
        
        # 更新参数
        optimizer.step()
        
        # 打印训练信息
        if batch_idx % 100 == 0:
            print(f'Epoch: {epoch}, Batch: {batch_idx}, Loss: {loss.item():.4f}')
```

---

### 2. 模型评估

```python
def evaluate(model, test_loader, device):
    model.eval()  # 设置为评估模式
    correct = 0
    total = 0
    
    with torch.no_grad():  # 禁用梯度计算
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
    
    accuracy = correct / total
    return accuracy
```

---

### 3. 保存和加载检查点

```python
# 保存检查点
def save_checkpoint(model, optimizer, epoch, loss, filepath):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }
    torch.save(checkpoint, filepath)

# 加载检查点
def load_checkpoint(model, optimizer, filepath):
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    return epoch, loss
```

---

### 4. 学习率调度

```python
from torch.optim.lr_scheduler import StepLR

scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

for epoch in range(num_epochs):
    train(...)
    scheduler.step()  # 更新学习率
```

---

## 总结

本文档涵盖了PyTorch中最常用的函数和方法。在实际使用中，建议：

1. **熟练掌握张量操作**: 这是PyTorch的基础
2. **理解自动微分机制**: 掌握梯度计算原理
3. **灵活使用nn.Module**: 构建自定义模型
4. **规范化训练流程**: train/eval模式切换，梯度清零等
5. **合理使用GPU**: 加速训练过程

更多详细信息，请参考[PyTorch官方文档](https://pytorch.org/docs/stable/index.html)。

---

**项目信息**:
- 项目名称: eat_pytorch_in_20_days
- 文档更新: 2026-01-20
- 作者: AI助手
