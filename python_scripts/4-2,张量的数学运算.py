#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件名: 4-2,张量的数学运算.py
描述: PyTorch教程 - 张量的数学运算
     本文件从Jupyter Notebook转换而来，包含相关示例代码和说明
作者: 从Jupyter Notebook转换
日期: 2026-01-20
"""

# Converted from Jupyter Notebook: 4-2,张量的数学运算.ipynb


# ==================================================
# CELL 0: Markdown
# # 4-2,张量的数学运算
# 
# 张量数学运算主要有：标量运算，向量运算，矩阵运算，以及 使用非常强大而灵活的爱因斯坦求和函数torch.einsum进行任意维的张量运算。
# 
# 此外我们还会介绍张量运算的广播机制。
# 
# 本篇文章内容如下：
# 
# * 标量运算
# 
# * 向量运算
# 
# * 矩阵运算
# 
# * 任意维张量运算(torch.einsum)
# 
# * 广播机制
# 
# 本节中的torch.einsum的理解是重难点。
# ==================================================

# CELL 1: Code
import torch 
print("torch.__version__="+torch.__version__) 


# ==================================================
# CELL 3: Markdown
# ### 一，标量运算 (操作的张量至少是0维)
# ==================================================

# ==================================================
# CELL 4: Markdown
# 张量的数学运算符可以分为标量运算符、向量运算符、以及矩阵运算符。
# 
# 加减乘除乘方，以及三角函数，指数，对数等常见函数，逻辑比较运算符等都是标量运算符。
# 
# 标量运算符的特点是对张量实施逐元素运算。
# 
# 有些标量运算符对常用的数学运算符进行了重载。并且支持类似numpy的广播特性。
# ==================================================

# CELL 5: Code
import torch 
import numpy as np 


# CELL 6: Code
a = torch.tensor(1.0)
b = torch.tensor(2.0)
a+b 


# CELL 7: Code
a = torch.tensor([[1.0,2],[-3,4.0]])
b = torch.tensor([[5.0,6],[7.0,8.0]])
a+b  #运算符重载


# CELL 8: Code
a-b 

# CELL 9: Code
a*b 

# CELL 10: Code
a/b

# CELL 11: Code
a**2

# CELL 12: Code
a**(0.5)


# CELL 13: Code
a%3 #求模


# CELL 14: Code
torch.div(a, b, rounding_mode='floor')  #地板除法

# CELL 15: Code
a>=2 # torch.ge(a,2)  #ge: greater_equal缩写

# CELL 16: Code
(a>=2)&(a<=3)

# CELL 17: Code
(a>=2)|(a<=3)

# CELL 18: Code
a==5 #torch.eq(a,5)

# CELL 19: Code
torch.sqrt(a)

# CELL 20: Code
a = torch.tensor([1.0,8.0])
b = torch.tensor([5.0,6.0])
c = torch.tensor([6.0,7.0])

d = a+b+c
print(d)

# CELL 21: Code
print(torch.max(a,b))

# CELL 22: Code
print(torch.min(a,b))

# CELL 23: Code
x = torch.tensor([2.6,-2.7])

print(torch.round(x)) #保留整数部分，四舍五入
print(torch.floor(x)) #保留整数部分，向下归整
print(torch.ceil(x))  #保留整数部分，向上归整
print(torch.trunc(x)) #保留整数部分，向0归整


# CELL 24: Code
x = torch.tensor([2.6,-2.7])
print(torch.fmod(x,2)) #作除法取余数 
print(torch.remainder(x,2)) #作除法取剩余的部分，结果恒正


# CELL 25: Code
# 幅值裁剪
x = torch.tensor([0.9,-0.8,100.0,-20.0,0.7])
y = torch.clamp(x,min=-1,max = 1)
z = torch.clamp(x,max = 1)
print(y)
print(z)

# CELL 26: Code
relu = lambda x:x.clamp(min=0.0)
relu(torch.tensor(5.0))


# ==================================================
# CELL 28: Markdown
# ### 二，向量运算 （原则上操作的张量至少是一维张量）
# ==================================================

# ==================================================
# CELL 29: Markdown
# 向量运算符只在一个特定轴上运算，将一个向量映射到一个标量或者另外一个向量。
# ==================================================

# CELL 30: Code
#统计值

a = torch.arange(1,10).float().view(3,3)

print(torch.sum(a))
print(torch.mean(a))
print(torch.max(a))
print(torch.min(a))
print(torch.prod(a)) #累乘
print(torch.std(a))  #标准差
print(torch.var(a))  #方差
print(torch.median(a)) #中位数



# CELL 31: Code
#指定维度计算统计值
b = torch.arange(1,10).float().view(3,3)
print(b)
print(torch.max(b,dim = 0))
print(torch.max(b,dim = 1))


# CELL 32: Code
#cum扫描
a = torch.arange(1,10)

print(torch.cumsum(a,0))
print(torch.cumprod(a,0))
print(torch.cummax(a,0).values)
print(torch.cummax(a,0).indices)
print(torch.cummin(a,0))


# CELL 33: Code
#torch.sort和torch.topk可以对张量排序
a = torch.tensor([[9,7,8],[1,3,2],[5,6,4]]).float()
print(torch.topk(a,2,dim = 0),"\n")
print(torch.topk(a,2,dim = 1),"\n")
print(torch.sort(a,dim = 1),"\n")

#利用torch.topk可以在Pytorch中实现KNN算法


# ==================================================
# CELL 35: Markdown
# ### 三，矩阵运算 （操作的张量至少是二维张量）
# ==================================================

# ==================================================
# CELL 36: Markdown
# 矩阵必须是二维的。类似torch.tensor([1,2,3])这样的不是矩阵。
# 
# 矩阵运算包括：矩阵乘法，矩阵逆，矩阵求迹，矩阵范数，矩阵行列式，矩阵求特征值，矩阵分解等运算。
# ==================================================

# CELL 37: Code
#矩阵乘法
a = torch.tensor([[1,2],[3,4]])
b = torch.tensor([[2,0],[0,2]])
print(a@b)  #等价于torch.matmul(a,b) 或 torch.mm(a,b)

# CELL 38: Code
#高维张量的矩阵乘法在后面的维度上进行
a = torch.randn(5,5,6)
b = torch.randn(5,6,4)
(a@b).shape 


# CELL 39: Code
#矩阵转置
a = torch.tensor([[1.0,2],[3,4]])
print(a.t())

# CELL 40: Code
#矩阵逆，必须为浮点类型
a = torch.tensor([[1.0,2],[3,4]])
print(torch.inverse(a))

# CELL 41: Code
#矩阵求trace
a = torch.tensor([[1.0,2],[3,4]])
print(torch.trace(a))

# CELL 42: Code
#矩阵求范数
a = torch.tensor([[1.0,2],[3,4]])
print(torch.norm(a))


# CELL 43: Code
#矩阵行列式
a = torch.tensor([[1.0,2],[3,4]])
print(torch.det(a))


# CELL 44: Code
#矩阵特征值和特征向量
a = torch.tensor([[1.0,2],[-5,4]],dtype = torch.float)
print(torch.linalg.eig(a))

#两个特征值分别是 -2.5+2.7839j, 2.5-2.7839j 


# CELL 45: Code
#矩阵QR分解, 将一个方阵分解为一个正交矩阵q和上三角矩阵r
#QR分解实际上是对矩阵a实施Schmidt正交化得到q

a  = torch.tensor([[1.0,2.0],[3.0,4.0]])
q,r = torch.linalg.qr(a)
print(q,"\n")
print(r,"\n")
print(q@r)



# CELL 47: Code
#矩阵svd分解
#svd分解可以将任意一个矩阵分解为一个正交矩阵u,一个对角阵s和一个正交矩阵v.t()的乘积
#svd常用于矩阵压缩和降维
a=torch.tensor([[1.0,2.0],[3.0,4.0],[5.0,6.0]])

u,s,v = torch.linalg.svd(a)

print(u,"\n")
print(s,"\n")
print(v,"\n")

import torch.nn.functional as F 
print(u@F.pad(torch.diag(s),(0,0,0,1))@v.t())

#利用svd分解可以在Pytorch中实现主成分分析降维



# ==================================================
# CELL 49: Markdown
# ### 四，任意维张量运算(torch.einsum)
# ==================================================

# ==================================================
# CELL 50: Markdown
# 如果问pytorch中最强大的一个数学函数是什么？
# 
# 我会说是torch.einsum：爱因斯坦求和函数。
# 
# 它几乎是一个"万能函数"：能实现超过一万种功能的函数。
# 
# 不仅如此，和其它pytorch中的函数一样，torch.einsum是支持求导和反向传播的，并且计算效率非常高。
# 
# einsum 提供了一套既简洁又优雅的规则，可实现包括但不限于：内积，外积，矩阵乘法，转置和张量收缩（tensor contraction）等张量操作，熟练掌握 einsum 可以很方便的实现复杂的张量操作，而且不容易出错。
# 
# 尤其是在一些包括batch维度的高阶张量的相关计算中，若使用普通的矩阵乘法、求和、转置等算子来实现很容易出现维度匹配等问题，若换成einsum则会特别简单。
# 
# 套用一句深度学习paper标题当中非常时髦的话术，einsum is all you needed 😋！
# ==================================================

# ==================================================
# CELL 51: Markdown
# #### 1，einsum规则原理
# ==================================================

# ==================================================
# CELL 52: Markdown
# 顾名思义，einsum这个函数的思想起源于家喻户晓的小爱同学：爱因斯坦~。
# 
# 很久很久以前，小爱同学在捣鼓广义相对论。广义相对论表述各种物理量用的都是张量。
# 
# 比如描述时空有一个四维时空度规张量，描述电磁场有一个电磁张量，描述运动的有能量动量张量。
# 
# 在理论物理学家中，小爱同学的数学基础不算特别好，在捣鼓这些张量的时候，他遇到了一个比较头疼的问题：公式太长太复杂了。
# 
# 有没有什么办法让这些张量运算公式稍微显得对人类友好一些呢，能不能减少一些那种扭曲的$\sum$求和符号呢？
# 
# 小爱发现，求和导致维度收缩，因此求和符号操作的指标总是只出现在公式的一边。
# 
# 例如在我们熟悉的矩阵乘法中
# 
# $$C_{ij} = \sum_{k} A_{ik} B_{kj}$$
# 
# k这个下标被求和了，求和导致了这个维度的消失，所以它只出现在右边而不出现在左边。
# 
# 这种只出现在张量公式的一边的下标被称之为哑指标，反之为自由指标。
# 
# 小爱同学脑瓜子一转，反正这种只出现在一边的哑指标一定是被求和求掉的，干脆把对应的$\sum$求和符号省略得了。
# 
# 这就是爱因斯坦求和约定：
# 
#  <font color="red">**只出现在公式一边的指标叫做哑指标，针对哑指标的$\sum$求和符号可以省略。** </font>
# 
# 公式立刻清爽了很多。
# 
# $$C_{ij} =  A_{ik} B_{kj}$$
# 
# 这个公式表达的含义如下：
# 
# C这个张量的第i行第j列由$A$这个张量的第i行第k列和$B$这个张量的第k行第j列相乘，这样得到的是一个三维张量$D$, 其元素为$D_{ikj}$，然后对$D$在维度k上求和得到。
# 
# 公式展现形式中除了省去了求和符号，还省去了乘法符号(代数通识)。
# 
# 
# 借鉴爱因斯坦求和约定表达张量运算的清爽整洁，numpy、tensorflow和 torch等库中都引入了 einsum这个函数。
# 
# 上述矩阵乘法可以被einsum这个函数表述成
# 
# 
# ```python
# C = torch.einsum("ik,kj->ij",A,B)
# ```
# 
# 这个函数的规则原理非常简洁，3句话说明白。
# 
# <font color="red">
# 
# * 1，用元素计算公式来表达张量运算。
# 
# * 2，只出现在元素计算公式箭头左边的指标叫做哑指标。
# 
# * 3，省略元素计算公式中对哑指标的求和符号。
# 
# </font>
# 
# ==================================================

# CELL 53: Code
import torch 

A = torch.tensor([[1,2],[3,4.0]])
B = torch.tensor([[5,6],[7,8.0]])

C1 = A@B
print(C1)

C2 = torch.einsum("ik,kj->ij",[A,B])
print(C2)

# ==================================================
# CELL 56: Markdown
# #### 2，einsum基础范例
# ==================================================

# ==================================================
# CELL 57: Markdown
# einsum这个函数的精髓实际上是第一条:
# 
# 用元素计算公式来表达张量运算。
# 
# 而绝大部分张量运算都可以用元素计算公式很方便地来表达，这也是它为什么会那么神通广大。
# ==================================================

# CELL 58: Code
#例1，张量转置
A = torch.randn(3,4,5)

#B = torch.permute(A,[0,2,1])
B = torch.einsum("ijk->ikj",A) 

print("before:",A.shape)
print("after:",B.shape)

# CELL 59: Code
#例2，取对角元
A = torch.randn(5,5)
#B = torch.diagonal(A)
B = torch.einsum("ii->i",A)
print("before:",A.shape)
print("after:",B.shape)

# CELL 60: Code
#例3，求和降维
A = torch.randn(4,5)
#B = torch.sum(A,1)
B = torch.einsum("ij->i",A)
print("before:",A.shape)
print("after:",B.shape)

# CELL 62: Code
#例4，哈达玛积
A = torch.randn(5,5)
B = torch.randn(5,5)
#C=A*B
C = torch.einsum("ij,ij->ij",A,B)
print("before:",A.shape, B.shape)
print("after:",C.shape)

# CELL 64: Code
#例5，向量内积
A = torch.randn(10)
B = torch.randn(10)
#C=torch.dot(A,B)
C = torch.einsum("i,i->",A,B)
print("before:",A.shape, B.shape)
print("after:",C.shape)

# CELL 66: Code
#例6，向量外积(类似笛卡尔积)
A = torch.randn(10)
B = torch.randn(5)
#C = torch.outer(A,B)
C = torch.einsum("i,j->ij",A,B)
print("before:",A.shape, B.shape)
print("after:",C.shape)

# CELL 68: Code
#例7，矩阵乘法
A = torch.randn(5,4)
B = torch.randn(4,6)
#C = torch.matmul(A,B)
C = torch.einsum("ik,kj->ij",A,B)
print("before:",A.shape, B.shape)
print("after:",C.shape)

# CELL 70: Code
#例8，张量缩并
A = torch.randn(3,4,5)
B = torch.randn(4,3,6)
#C = torch.tensordot(A,B,dims=[(0,1),(1,0)])
C = torch.einsum("ijk,jih->kh",A,B)
print("before:",A.shape, B.shape)
print("after:",C.shape)

# ==================================================
# CELL 73: Markdown
# #### 3，einsum高级范例
# ==================================================

# ==================================================
# CELL 74: Markdown
# einsum可用于超过两个张量的计算。
# 
# 例如：双线性变换。这是向量内积的一种扩展，一种常用的注意力机制实现方式)
# 
# 不考虑batch维度时，双线性变换的公式如下:
# 
# $$A = qWk^T $$
# 
# 考虑batch维度时，无法用矩阵乘法表示，可以用元素计算公式表达如下：
# 
# $$A_{ij} = \sum_{k}\sum_{l}Q_{ik}W_{jkl}K_{il} = Q_{ik}W_{jkl}K_{il}$$
# 
# ==================================================

# CELL 75: Code
#例9，bilinear注意力机制

#====不考虑batch维度====
q = torch.randn(10) #query_features
k = torch.randn(10) #key_features
W = torch.randn(5,10,10) #out_features,query_features,key_features
b = torch.randn(5) #out_features

#a = q@W@k.t()+b  
a = torch.bilinear(q,k,W,b)
print("a.shape:",a.shape)


#=====考虑batch维度====
Q = torch.randn(8,10)    #batch_size,query_features
K = torch.randn(8,10)    #batch_size,key_features
W = torch.randn(5,10,10) #out_features,query_features,key_features
b = torch.randn(5)       #out_features

#A = torch.bilinear(Q,K,W,b)
A = torch.einsum('bq,oqk,bk->bo',Q,W,K) + b
print("A.shape:",A.shape)


# ==================================================
# CELL 77: Markdown
# 我们也可以用einsum来实现更常见的scaled-dot-product 形式的 Attention.
# 
# 
# 不考虑batch维度时，scaled-dot-product形式的Attention用矩阵乘法公式表示如下:
# 
# $$ a = softmax(\frac{q k^T}{d_k})$$
# 
# 考虑batch维度时，无法用矩阵乘法表示，可以用元素计算公式表达如下：
# 
# $$ A_{ij} = softmax(\frac{Q_{in}K_{ijn}}{d_k})$$
# ==================================================

# CELL 78: Code
#例10，scaled-dot-product注意力机制

#====不考虑batch维度====
q = torch.randn(10)  #query_features
k = torch.randn(6,10) #key_size, key_features

d_k = k.shape[-1]
a = torch.softmax(q@k.t()/d_k,-1) 

print("a.shape=",a.shape )

#====考虑batch维度====
Q = torch.randn(8,10)  #batch_size,query_features
K = torch.randn(8,6,10) #batch_size,key_size,key_features

d_k = K.shape[-1]
A = torch.softmax(torch.einsum("in,ijn->ij",Q,K)/d_k,-1) 

print("A.shape=",A.shape )


# CELL 80: Code
#性能测试

#=====考虑batch维度====
Q = torch.randn(80,100)    #batch_size,query_features
K = torch.randn(80,100)    #batch_size,key_features
W = torch.randn(50,100,100) #out_features,query_features,key_features
b = torch.randn(50)       #out_features


# CELL 81: Code
# %%timeit 
A = torch.bilinear(Q,K,W,b)

# CELL 82: Code
# %%timeit 
A = torch.einsum('bq,oqk,bk->bo',Q,W,K) + b

# ==================================================
# CELL 84: Markdown
# ### 五，广播机制
# ==================================================

# ==================================================
# CELL 85: Markdown
# Pytorch的广播规则和numpy是一样的:
# 
# * 1、如果张量的维度不同，将维度较小的张量进行扩展，直到两个张量的维度都一样。
# * 2、如果两个张量在某个维度上的长度是相同的，或者其中一个张量在该维度上的长度为1，那么我们就说这两个张量在该维度上是相容的。
# * 3、如果两个张量在所有维度上都是相容的，它们就能使用广播。
# * 4、广播之后，每个维度的长度将取两个张量在该维度长度的较大值。
# * 5、在任何一个维度上，如果一个张量的长度为1，另一个张量长度大于1，那么在该维度上，就好像是对第一个张量进行了复制。
# 
# torch.broadcast_tensors可以将多个张量根据广播规则转换成相同的维度。
# 
# 维度扩展允许的操作有两种：
# 1，增加一个维度
# 2，对长度为1的维度进行复制扩展
# ==================================================

# CELL 86: Code
a = torch.tensor([1,2,3])
b = torch.tensor([[0,0,0],[1,1,1],[2,2,2]])
print(b + a) 

# CELL 87: Code
torch.cat([a[None,:]]*3,dim=0) + b  

# CELL 88: Code
a_broad,b_broad = torch.broadcast_tensors(a,b)
print(a_broad,"\n")
print(b_broad,"\n")
print(a_broad + b_broad) 

# ==================================================
# CELL 90: Markdown
# **如果本书对你有所帮助，想鼓励一下作者，记得给本项目加一颗星星star⭐️，并分享给你的朋友们喔😊!**
# 
# 如果对本书内容理解上有需要进一步和作者交流的地方，欢迎在公众号"算法美食屋"下留言。作者时间和精力有限，会酌情予以回复。
# 
# 也可以在公众号后台回复关键字：**加群**，加入读者交流群和大家讨论。
# 
# ![算法美食屋logo.png](https://tva1.sinaimg.cn/large/e6c9d24egy1h41m2zugguj20k00b9q46.jpg)
# ==================================================
