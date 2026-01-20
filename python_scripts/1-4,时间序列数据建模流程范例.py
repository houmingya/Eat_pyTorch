#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件名: 1-4,时间序列数据建模流程范例.py
描述: PyTorch教程 - 时间序列数据建模流程范例
     本文件从Jupyter Notebook转换而来，包含相关示例代码和说明
作者: 从Jupyter Notebook转换
日期: 2026-01-20
"""

# Converted from Jupyter Notebook: 1-4,时间序列数据建模流程范例.ipynb


# ==================================================
# CELL 0: Markdown
# # 1-4,时间序列数据建模流程范例
# ==================================================

# ==================================================
# CELL 1: Markdown
# 2020年发生的新冠肺炎疫情灾难给各国人民的生活造成了诸多方面的影响。
# 
# 有的同学是收入上的，有的同学是感情上的，有的同学是心理上的，还有的同学是体重上的。
# 
# 本文基于中国2020年3月之前的疫情数据，建立时间序列RNN模型，对中国的新冠肺炎疫情结束时间进行预测。
# ==================================================

# ==================================================
# CELL 2: Markdown
# ![](./data/疫情前后对比.png)
# ==================================================

# CELL 3: Code
import torch 
print("torch.__version__ = ", torch.__version__)



# ==================================================
# CELL 4: Markdown
# <br>
# 
# <font color="red">
# 
# 公众号 **算法美食屋** 回复关键词：**pytorch**， 获取本项目源码和所用数据集百度云盘下载链接。
# 
# </font>
# ==================================================

# ==================================================
# CELL 5: Markdown
# ## 一，准备数据
# ==================================================

# ==================================================
# CELL 6: Markdown
# 本文的数据集取自tushare，获取该数据集的方法参考了以下文章。
# 
# 《https://zhuanlan.zhihu.com/p/109556102》
# 
# ![](./data/1-4-新增人数.png)
# ==================================================

# CELL 7: Code
import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt


# CELL 8: Code
# %matplotlib inline
# %config InlineBackend.figure_format = 'svg'

df = pd.read_csv("./eat_pytorch_datasets/covid-19.csv",sep = "\t")
df.plot(x = "date",y = ["confirmed_num","cured_num","dead_num"],figsize=(10,6))
plt.xticks(rotation=60);


# CELL 9: Code
dfdata = df.set_index("date")
dfdiff = dfdata.diff(periods=1).dropna()
dfdiff = dfdiff.reset_index("date")

dfdiff.plot(x = "date",y = ["confirmed_num","cured_num","dead_num"],figsize=(10,6))
plt.xticks(rotation=60)
dfdiff = dfdiff.drop("date",axis = 1).astype("float32")


# CELL 10: Code
dfdiff.head()

# ==================================================
# CELL 11: Markdown
# 下面我们通过继承torch.utils.data.Dataset实现自定义时间序列数据集。
# 
# torch.utils.data.Dataset是一个抽象类，用户想要加载自定义的数据只需要继承这个类，并且覆写其中的两个方法即可：
# 
# * `__len__`:实现len(dataset)返回整个数据集的大小。
# * `__getitem__`:用来获取一些索引的数据，使`dataset[i]`返回数据集中第i个样本。
# 
# 不覆写这两个方法会直接返回错误。
# ==================================================

# CELL 12: Code
import torch 
from torch import nn 
from torch.utils.data import Dataset,DataLoader,TensorDataset


#用某日前8天窗口数据作为输入预测该日数据
WINDOW_SIZE = 8

class Covid19Dataset(Dataset):
        
    def __len__(self):
        return len(dfdiff) - WINDOW_SIZE
    
    def __getitem__(self,i):
        x = dfdiff.loc[i:i+WINDOW_SIZE-1,:]
        feature = torch.tensor(x.values)
        y = dfdiff.loc[i+WINDOW_SIZE,:]
        label = torch.tensor(y.values)
        return (feature,label)
    
ds_train = Covid19Dataset()

#数据较小，可以将全部训练数据放入到一个batch中，提升性能
dl_train = DataLoader(ds_train,batch_size = 38)

for features,labels in dl_train:
    break 
    
#dl_train同时作为验证集
dl_val = dl_train


# ==================================================
# CELL 13: Markdown
# ## 二，定义模型
# ==================================================

# ==================================================
# CELL 14: Markdown
# 使用Pytorch通常有三种方式构建模型：使用nn.Sequential按层顺序构建模型，继承nn.Module基类构建自定义模型，继承nn.Module基类构建模型并辅助应用模型容器进行封装。
# 
# 此处选择第二种方式构建模型。
# 
# ==================================================

# CELL 15: Code
import torch
from torch import nn 
import importlib 
import torchkeras 

torch.random.seed()

class Block(nn.Module):
    def __init__(self):
        super(Block,self).__init__()
    
    def forward(self,x,x_input):
        x_out = torch.max((1+x)*x_input[:,-1,:],torch.tensor(0.0))
        return x_out
    
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # 3层lstm
        self.lstm = nn.LSTM(input_size = 3,hidden_size = 3,num_layers = 5,batch_first = True)
        self.linear = nn.Linear(3,3)
        self.block = Block()
        
    def forward(self,x_input):
        x = self.lstm(x_input)[0][:,-1,:]
        x = self.linear(x)
        y = self.block(x,x_input)
        return y
        
net = Net()
print(net)



# CELL 16: Code
from torchkeras import summary
summary(net,input_data=features);

# ==================================================
# CELL 18: Markdown
# ### 三，训练模型
# ==================================================

# ==================================================
# CELL 19: Markdown
# 训练Pytorch通常需要用户编写自定义训练循环，训练循环的代码风格因人而异。
# 
# 有3类典型的训练循环代码风格：脚本形式训练循环，函数形式训练循环，类形式训练循环。
# 
# 此处我们通过引入torchkeras库中的KerasModel工具来训练模型，无需编写自定义循环。
# 
# torchkeras详情:  https://github.com/lyhue1991/torchkeras
# 
# 注：循环神经网络调试较为困难，需要设置多个不同的学习率多次尝试，以取得较好的效果。
# 
# ==================================================

# CELL 20: Code
from torchmetrics.regression import MeanAbsolutePercentageError

def mspe(y_pred,y_true):
    err_percent = (y_true - y_pred)**2/(torch.max(y_true**2,torch.tensor(1e-7)))
    return torch.mean(err_percent)

net = Net() 
loss_fn = mspe
metric_dict = {"mape":MeanAbsolutePercentageError()}

optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.0001)

# CELL 21: Code
from torchkeras import KerasModel 
keras_model = KerasModel(net,
       loss_fn = loss_fn,
       metrics_dict= metric_dict,
       optimizer = optimizer,
       lr_scheduler = lr_scheduler) 


# CELL 22: Code
# Train the model
dfhistory = keras_model.fit(train_data=dl_train,
            val_data=dl_val,
            epochs=100,
            ckpt_path='checkpoint',
            patience=10,
            monitor='val_loss',
            mode='min',
            callbacks=None,
            plot=True,
            cpu=True
            )


# ==================================================
# CELL 24: Markdown
# ### 四，评估模型
# ==================================================

# ==================================================
# CELL 25: Markdown
# 评估模型一般要设置验证集或者测试集，由于此例数据较少，我们仅仅可视化损失函数在训练集上的迭代情况。
# ==================================================

# CELL 26: Code
# Evaluate model performance
keras_model.evaluate(dl_val)


# ==================================================
# CELL 27: Markdown
# ### 五，使用模型
# ==================================================

# ==================================================
# CELL 28: Markdown
# 此处我们使用模型预测疫情结束时间，即 新增确诊病例为0 的时间。
# ==================================================

# CELL 29: Code
#使用dfresult记录现有数据以及此后预测的疫情数据
dfresult = dfdiff[["confirmed_num","cured_num","dead_num"]].copy()
dfresult.tail()

# CELL 30: Code
#预测此后1000天的新增走势,将其结果添加到dfresult中
for i in range(1000):
    arr_input = torch.unsqueeze(torch.from_numpy(dfresult.values[-38:,:]),axis=0)
    arr_predict = keras_model.forward(arr_input)

    dfpredict = pd.DataFrame(torch.floor(arr_predict).data.numpy(),
                columns = dfresult.columns)
    dfresult = pd.concat([dfresult,dfpredict],ignore_index=True)
    

# CELL 31: Code
dfresult.query("confirmed_num==0").head()
# 第62天开始新增确诊降为0
# 注：该预测偏乐观


# CELL 33: Code
dfresult.query("cured_num==0").head()
# 第160天开始新增治愈降为0.
# 注: 该预测偏悲观，并且存在问题，如果将每天新增治愈人数加起来，将超过累计确诊人数。

# ==================================================
# CELL 35: Markdown
# ### 六，保存模型
# ==================================================

# ==================================================
# CELL 36: Markdown
# 模型权重保存在了model.ckpt_path路径。
# ==================================================

# CELL 37: Code
model.load_ckpt('checkpoint') #可以加载权重

# ==================================================
# CELL 38: Markdown
# **如果本书对你有所帮助，想鼓励一下作者，记得给本项目加一颗星星star⭐️，并分享给你的朋友们喔😊!**
# 
# 如果对本书内容理解上有需要进一步和作者交流的地方，欢迎在公众号"算法美食屋"下留言。作者时间和精力有限，会酌情予以回复。
# 
# 也可以在公众号后台回复关键字：**加群**，加入读者交流群和大家讨论。
# 
# ![算法美食屋logo.png](https://tva1.sinaimg.cn/large/e6c9d24egy1h41m2zugguj20k00b9q46.jpg)
# ==================================================
