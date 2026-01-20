#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件名: 2-1,张量数据结构.py
描述: PyTorch张量(Tensor)数据结构的基础教程
     本文件介绍张量的数据类型、维度、尺寸以及与numpy数组的转换等核心概念
作者: 从Jupyter Notebook转换
日期: 2026-01-20
"""

# Converted from Jupyter Notebook: 2-1,张量数据结构.ipynb


# ==================================================
# CELL 0: Markdown
# # 2-1,张量数据结构
# 
# Pytorch的基本数据结构是张量Tensor。张量即多维数组。Pytorch的张量和numpy中的array很类似。
# 
# 本节我们主要介绍张量的数据类型、张量的维度、张量的尺寸、张量和numpy数组等基本概念。
# ==================================================

# CELL 1: Code
# 导入PyTorch库
import torch 
# 打印PyTorch版本信息，用于确认环境配置
print("torch.__version__="+torch.__version__) 


# ==================================================
# CELL 2: Markdown
# ### 一，张量的数据类型
# ==================================================

# ==================================================
# CELL 3: Markdown
# 张量的数据类型和numpy.array基本一一对应，但是不支持str类型。
# 
# 包括:
# 
# torch.float64(torch.double),
# 
# **torch.float32(torch.float)**,
# 
# torch.float16,
# 
# torch.int64(torch.long),
# 
# torch.int32(torch.int),
# 
# torch.int16,
# 
# torch.int8,
# 
# torch.uint8,
# 
# torch.bool
# 
# 一般神经网络建模使用的都是torch.float32类型。
# ==================================================

# CELL 4: Code
# 导入必要的库
import numpy as np  # numpy: 科学计算库，用于数组操作
import torch  # PyTorch主库

# ========== 张量的自动类型推断 ==========
# torch.tensor() 函数会根据输入数据自动推断数据类型

# 创建整数张量，自动推断为int64(torch.long)类型
i = torch.tensor(1)
print(i, i.dtype)  # 输出: tensor(1) torch.int64

# 创建浮点数张量，自动推断为float32(torch.float)类型
x = torch.tensor(2.0)
print(x, x.dtype)  # 输出: tensor(2.) torch.float32

# 创建布尔张量，自动推断为bool类型
b = torch.tensor(True)
print(b, b.dtype)  # 输出: tensor(True) torch.bool

# CELL 5: Code
# ========== 指定张量的数据类型 ==========
# 使用dtype参数显式指定张量的数据类型

# 创建int32类型的整数张量
i = torch.tensor(1, dtype=torch.int32)
print(i, i.dtype)  # 输出: tensor(1, dtype=torch.int32) torch.int32

# 创建double(float64)类型的浮点张量
x = torch.tensor(2.0, dtype=torch.double)
print(x, x.dtype)  # 输出: tensor(2., dtype=torch.float64) torch.float64


# CELL 6: Code
# ========== 使用特定类型构造函数创建张量 ==========
# PyTorch提供了各种类型专用的构造函数

# 使用IntTensor创建整数张量
i = torch.IntTensor(1)
print(i, i.dtype)  # 输出: tensor([0], dtype=torch.int32) torch.int32

# 使用Tensor创建浮点张量（等价于torch.FloatTensor）
x = torch.Tensor(np.array(2.0))
print(x, x.dtype)  # 输出: tensor(2.) torch.float32

# 使用BoolTensor创建布尔张量（非零值转为True，零值转为False）
b = torch.BoolTensor(np.array([1, 0, 2, 0]))
print(b, b.dtype)  # 输出: tensor([True, False, True, False]) torch.bool



# CELL 7: Code
# ========== 张量类型转换的三种方法 ==========

# 创建一个整数张量
i = torch.tensor(1)
print(i, i.dtype)  # 输出: tensor(1) torch.int64

# 方法1: 调用float()方法转换成浮点类型
x = i.float()
print(x, x.dtype)  # 输出: tensor(1.) torch.float32

# 方法2: 使用type()函数指定目标类型
y = i.type(torch.float)
print(y, y.dtype)  # 输出: tensor(1.) torch.float32

# 方法3: 使用type_as()方法转换成与某个张量相同的类型
z = i.type_as(x)
print(z, z.dtype)  # 输出: tensor(1.) torch.float32


# ==================================================
# CELL 8: Markdown
# ### 二，张量的维度
# ==================================================

# ==================================================
# CELL 9: Markdown
# 不同类型的数据可以用不同维度(dimension)的张量来表示。
# 
# 标量为0维张量，向量为1维张量，矩阵为2维张量。
# 
# 彩色图像有rgb三个通道，可以表示为3维张量。
# 
# 视频还有时间维，可以表示为4维张量。
# 
# 可以简单地总结为：有几层中括号，就是多少维的张量。
# ==================================================

# CELL 10: Code
"""
标量(Scalar): 0维张量，单个数值
- 没有方向和维度
- 使用dim()方法返回0
"""
scalar = torch.tensor(True)
print(scalar)          # 输出: tensor(True)
print(scalar.dim())    # 输出: 0 (表示0维张量)


# CELL 11: Code
"""
向量(Vector): 1维张量，一维数组
- 常用于表示特征向量、时间序列等
- 使用dim()方法返回1
"""
vector = torch.tensor([1.0, 2.0, 3.0, 4.0])  # 包含4个元素的向量
print(vector)         # 输出: tensor([1., 2., 3., 4.])
print(vector.dim())   # 输出: 1 (表示1维张量)


# CELL 12: Code
"""
矩阵(Matrix): 2维张量，二维数组
- 常用于表示表格数据、灰度图像等
- 使用dim()方法返回2
"""
matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])  # 2x2矩阵
print(matrix)         # 输出: tensor([[1., 2.], [3., 4.]])
print(matrix.dim())   # 输出: 2 (表示2维张量)

# CELL 13: Code
"""
3维张量: 通常用于表示RGB彩色图像、时间序列数据等
- 图像: (通道, 高度, 宽度) 或 (批次, 高度, 宽度)
- 使用dim()方法返回3
"""
tensor3 = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])  # 2x2x2的3维张量
print(tensor3)        # 输出3维张量结构
print(tensor3.dim())  # 输出: 3 (表示3维张量)

# CELL 14: Code
"""
4维张量: 通常用于批量图像数据或视频数据
- 批量图像: (批次, 通道, 高度, 宽度)
- 视频: (批次, 时间, 高度, 宽度)
- 使用dim()方法返回4
"""
tensor4 = torch.tensor([[[[1.0, 1.0], [2.0, 2.0]], [[3.0, 3.0], [4.0, 4.0]]],
                        [[[5.0, 5.0], [6.0, 6.0]], [[7.0, 7.0], [8.0, 8.0]]]])  # 2x2x2x2的4维张量
print(tensor4)        # 输出4维张量结构
print(tensor4.dim())  # 输出: 4 (表示4维张量)

# ==================================================
# CELL 15: Markdown
# ### 三，张量的尺寸
# ==================================================

# ==================================================
# CELL 16: Markdown
# 可以使用 shape属性或者 size()方法查看张量在每一维的长度.
# 
# 可以使用view方法改变张量的尺寸。
# 
# 如果view方法改变尺寸失败，可以使用reshape方法.
# ==================================================

# CELL 17: Code
"""
查看和修改张量的尺寸(Shape)
- size()方法: 返回张量的尺寸信息
- shape属性: 返回张量的尺寸信息（与size()等价）
"""
# 标量的尺寸是空tuple
scalar = torch.tensor(True)
print(scalar.size())   # 输出: torch.Size([])
print(scalar.shape)    # 输出: torch.Size([])

# CELL 18: Code
# 向量的尺寸是包含元素个数的tuple
vector = torch.tensor([1.0, 2.0, 3.0, 4.0])
print(vector.size())   # 输出: torch.Size([4])
print(vector.shape)    # 输出: torch.Size([4])

# CELL 19: Code
# 矩阵的尺寸是(行数, 列数)
matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(matrix.size())   # 输出: torch.Size([2, 2])

# CELL 20: Code
"""
使用view()方法改变张量尺寸（reshape操作）
- view()要求张量在内存中是连续的
- 可以使用-1让程序自动推断该维度的大小
- view()不会改变原张量，而是返回一个新视图
"""

# 创建一个包含0-11的一维张量
vector = torch.arange(0, 12)
print(vector)           # 输出: tensor([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11])
print(vector.shape)     # 输出: torch.Size([12])

# 将一维张量reshape成3行4列的二维张量
matrix34 = vector.view(3, 4)
print(matrix34)         # 输出: 3x4的矩阵
print(matrix34.shape)   # 输出: torch.Size([3, 4])

# 使用-1让程序自动推断列数（12个元素，4行，自动推断出3列）
matrix43 = vector.view(4, -1)  # -1表示该位置长度由程序自动推断
print(matrix43)         # 输出: 4x3的矩阵
print(matrix43.shape)   # 输出: torch.Size([4, 3])


# CELL 21: Code
"""
view() vs reshape()的区别：
- view()要求张量在内存中连续，对于转置等操作后的张量会失败
- reshape()会在必要时复制数据，保证操作成功
- is_contiguous()方法检查张量在内存中是否连续
"""

# 创建2x6的矩阵
matrix26 = torch.arange(0, 12).view(2, 6)
print(matrix26)         # 输出: 2x6的矩阵
print(matrix26.shape)   # 输出: torch.Size([2, 6])

# 转置操作会让张量存储结构不连续
matrix62 = matrix26.t()  # t()是转置操作
print(matrix62.is_contiguous())  # 输出: False (表示内存不连续)


# 直接使用view方法会失败，因为内存不连续
# matrix34 = matrix62.view(3, 4)  # 会报错!

# reshape方法会自动处理内存不连续的情况
matrix34 = matrix62.reshape(3, 4)  # 等价于 matrix62.contiguous().view(3, 4)
print(matrix34)         # 输出: 3x4的矩阵


# ==================================================
# CELL 23: Markdown
# ### 四，张量和numpy数组
# ==================================================

# ==================================================
# CELL 24: Markdown
# 可以用numpy方法从Tensor得到numpy数组，也可以用torch.from_numpy从numpy数组得到Tensor。
# 
# 这两种方法关联的Tensor和numpy数组是共享数据内存的。
# 
# 如果改变其中一个，另外一个的值也会发生改变。
# 
# 如果有需要，可以用张量的clone方法拷贝张量，中断这种关联。
# 
# 此外，还可以使用item方法从标量张量得到对应的Python数值。
# 
# 使用tolist方法从张量得到对应的Python数值列表。
# ==================================================

# CELL 25: Code
# 导入必要的库
import numpy as np  # NumPy: Python科学计算基础库
import torch        # PyTorch: 深度学习框架

# CELL 26: Code
"""
torch.from_numpy(): 从NumPy数组创建张量
注意: 创建的张量和原NumPy数组共享内存！
- 修改其中一个会影响另一个
- 这种设计提高了效率，避免数据复制
"""

# 创建一个全零的NumPy数组
arr = np.zeros(3)
# 从NumPy数组创建张量（共享内存）
tensor = torch.from_numpy(arr)

print("before add 1:")
print(arr)      # 输出: [0. 0. 0.]
print(tensor)   # 输出: tensor([0., 0., 0.], dtype=torch.float64)

print("\nafter add 1:")
# 给arr增加1，tensor也会随之改变（因为共享内存）
np.add(arr, 1, out=arr)
print(arr)      # 输出: [1. 1. 1.]
print(tensor)   # 输出: tensor([1., 1., 1.], dtype=torch.float64)


# CELL 27: Code
"""
tensor.numpy(): 从张量得到NumPy数组
注意: 得到的NumPy数组和原张量共享内存！
- 修改其中一个会影响另一个
- 带下划线的方法(如add_)表示原地操作，结果返回给调用张量
"""

# 创建一个全零的张量
tensor = torch.zeros(3)
# 将张量转换为NumPy数组（共享内存）
arr = tensor.numpy()

print("before add 1:")
print(tensor)   # 输出: tensor([0., 0., 0.])
print(arr)      # 输出: [0. 0. 0.]

print("\nafter add 1:")
# 使用带下划线的方法表示原地操作，计算结果会返回给调用张量
tensor.add_(1)  # 给tensor增加1，arr也会随之改变
# 等价于: torch.add(tensor, 1, out=tensor)
print(tensor)   # 输出: tensor([1., 1., 1.])
print(arr)      # 输出: [1. 1. 1.]


# CELL 28: Code
"""
使用clone()方法拷贝张量，中断内存共享
- clone()创建张量的深拷贝
- 拷贝后的张量和原张量内存独立
- 也可以使用tensor.data.numpy()
"""

# 创建一个全零的张量
tensor = torch.zeros(3)

# 使用clone()方法拷贝张量，拷贝后的张量和原始张量内存独立
arr = tensor.clone().numpy()  # 也可以使用 tensor.data.numpy()

print("before add 1:")
print(tensor)   # 输出: tensor([0., 0., 0.])
print(arr)      # 输出: [0. 0. 0.]

print("\nafter add 1:")
# 使用带下划线的方法表示原地操作，计算结果会返回给调用张量
tensor.add_(1)  # 给tensor增加1，arr不再随之改变（因为内存独立）
print(tensor)   # 输出: tensor([1., 1., 1.])
print(arr)      # 输出: [0. 0. 0.] (未改变)

# CELL 29: Code
"""
张量转换为Python原生数据类型
- item()方法: 将标量张量转换为Python数值
- tolist()方法: 将张量转换为Python列表
"""

# 将标量张量转换为Python数值
scalar = torch.tensor(1.0)
s = scalar.item()  # 提取标量值
print(s)           # 输出: 1.0
print(type(s))     # 输出: <class 'float'>

# 将张量转换为Python列表
tensor = torch.rand(2, 2)  # 创建2x2的随机张量
t = tensor.tolist()        # 转换为嵌套列表
print(t)                   # 输出: [[x, x], [x, x]] 格式的列表
print(type(t))             # 输出: <class 'list'>


# ==================================================
# CELL 31: Markdown
# **如果本书对你有所帮助，想鼓励一下作者，记得给本项目加一颗星星star⭐️，并分享给你的朋友们喔😊!**
# 
# 如果对本书内容理解上有需要进一步和作者交流的地方，欢迎在公众号"算法美食屋"下留言。作者时间和精力有限，会酌情予以回复。
# 
# 也可以在公众号后台回复关键字：**加群**，加入读者交流群和大家讨论。
# 
# ![算法美食屋logo.png](https://tva1.sinaimg.cn/large/e6c9d24egy1h41m2zugguj20k00b9q46.jpg)
# 
# ==================================================
