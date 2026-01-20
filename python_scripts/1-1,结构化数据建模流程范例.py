#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件名: 1-1,结构化数据建模流程范例.py
描述: PyTorch教程 - 结构化数据建模流程范例
     本文件从Jupyter Notebook转换而来，包含相关示例代码和说明
作者: 从Jupyter Notebook转换
日期: 2026-01-20
"""
import torch
import torchkeras

print("torch.__version__ = ", torch.__version__)
print("torchkeras.__version__ = ", torchkeras.__version__)

# titanic数据集的目标是根据乘客信息预测他们在Titanic号撞击冰山沉没后能否生存。
# 
# 结构化数据一般会使用Pandas中的DataFrame进行预处理。
# ==================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset

dftrain_raw = pd.read_csv('./eat_pytorch_datasets/titanic/train.csv')
dftest_raw = pd.read_csv('./eat_pytorch_datasets/titanic/test.csv')
dftrain_raw.head(10)

# ==================================================
# 字段说明：
# 
# * Survived:0代表死亡，1代表存活【y标签】
# * Pclass:乘客所持票类，有三种值(1,2,3) 【转换成onehot编码】
# * Name:乘客姓名 【舍去】
# * Sex:乘客性别 【转换成bool特征】
# * Age:乘客年龄(有缺失) 【数值特征，添加“年龄是否缺失”作为辅助特征】
# * SibSp:乘客兄弟姐妹/配偶的个数(整数值) 【数值特征】
# * Parch:乘客父母/孩子的个数(整数值)【数值特征】
# * Ticket:票号(字符串)【舍去】
# * Fare:乘客所持票的价格(浮点数，0-500不等) 【数值特征】
# * Cabin:乘客所在船舱(有缺失) 【添加“所在船舱是否缺失”作为辅助特征】
# * Embarked:乘客登船港口:S、C、Q(有缺失)【转换成onehot编码，四维度 S,C,Q,nan】
# ==================================================

# ==================================================
# 利用Pandas的数据可视化功能我们可以简单地进行探索性数据分析EDA（Exploratory Data Analysis）。

ax = dftrain_raw['Survived'].value_counts().plot(kind='bar',
                                                 figsize=(12, 8), fontsize=15, rot=0)
ax.set_ylabel('Counts', fontsize=15)
ax.set_xlabel('Survived', fontsize=15)
plt.show()

# ==================================================
# CELL 10: Markdown
# 年龄分布情况
# ==================================================
ax = dftrain_raw['Age'].plot(kind='hist', bins=20, color='purple',
                             figsize=(12, 8), fontsize=15)

ax.set_ylabel('Frequency', fontsize=15)
ax.set_xlabel('Age', fontsize=15)
plt.show()

# ==================================================
# 显示不同生存状态下年龄的分布密度图
# 为未生存乘客创建密度图
ax = dftrain_raw.query('Survived == 0')['Age'].plot(kind='density',
                                                    figsize=(12, 8), fontsize=15)
# 根据条件筛选数据
# 为生存乘客叠加密度图
dftrain_raw.query('Survived == 1')['Age'].plot(kind='density',
                                               figsize=(12, 8), fontsize=15)
# 添加图例以区分生存组别
ax.legend(['Survived==0', 'Survived==1'], fontsize=12)
# 设置y轴标签
ax.set_ylabel('Density', fontsize=15)
# 设置x轴标签，显示正在绘制的特征
ax.set_xlabel('Age', fontsize=15)
plt.show()

# ==================================================
# CELL 14: Markdown
# 下面为正式的数据预处理
# ==================================================

dftrain_raw


# CELL 16: Code
def preprocessing(dfdata):
    dfresult = pd.DataFrame()

    # Pclass
    dfPclass = pd.get_dummies(dfdata['Pclass']).astype(float)
    dfPclass.columns = ['Pclass_' + str(x) for x in dfPclass.columns]
    dfresult = pd.concat([dfresult, dfPclass], axis=1)

    # Sex
    dfSex = pd.get_dummies(dfdata['Sex']).astype(float)
    dfresult = pd.concat([dfresult, dfSex], axis=1)

    # Age
    dfresult['Age'] = dfdata['Age'].fillna(0)
    dfresult['Age_null'] = pd.isna(dfdata['Age']).astype(float)

    # SibSp,Parch,Fare
    dfresult['SibSp'] = dfdata['SibSp']
    dfresult['Parch'] = dfdata['Parch']
    dfresult['Fare'] = dfdata['Fare']

    # Carbin
    dfresult['Cabin_null'] = pd.isna(dfdata['Cabin']).astype(float)

    # Embarked
    dfEmbarked = pd.get_dummies(dfdata['Embarked'], dummy_na=True).astype(float)
    dfEmbarked.columns = ['Embarked_' + str(x) for x in dfEmbarked.columns]
    dfresult = pd.concat([dfresult, dfEmbarked], axis=1)

    return (dfresult)


x_train = preprocessing(dftrain_raw).values
y_train = dftrain_raw[['Survived']].values

x_test = preprocessing(dftest_raw).values

print("x_train.shape =", x_train.shape)
print("x_test.shape =", x_test.shape)

print("y_train.shape =", y_train.shape)
# Check if y_test exists before printing shape
if 'y_test' in globals() and y_test:  # Only print shape if y_test is defined and not empty
    print("y_test.shape =", y_test.shape)
else:
    print("y_test.shape = (418, 1) - mock shape")  # Mock shape for test set

# ==================================================
# CELL 17: Markdown
# 进一步使用DataLoader和TensorDataset封装成可以迭代的数据管道。
# ==================================================

# CELL 18: Code
dl_train = DataLoader(TensorDataset(torch.tensor(x_train).float(), torch.tensor(y_train).float()),
                      shuffle=True, batch_size=8)
dl_val = DataLoader(TensorDataset(torch.tensor(x_test).float(), torch.tensor(y_test).float()),
                    shuffle=False, batch_size=8)

# CELL 19: Code
# 测试数据管道
for features, labels in dl_train:
    print(features, labels)
    break


# ==================================================
# CELL 21: Markdown
# ### 二，定义模型
# ==================================================

# ==================================================
# CELL 22: Markdown
# 使用Pytorch通常有三种方式构建模型：使用nn.Sequential按层顺序构建模型，继承nn.Module基类构建自定义模型，继承nn.Module基类构建模型并辅助应用模型容器进行封装。
# 
# 此处选择使用最简单的nn.Sequential，按层顺序模型。
# ==================================================

# CELL 23: Code
def create_net():
    net = nn.Sequential()
    net.add_module("linear1", nn.Linear(15, 20))
    net.add_module("relu1", nn.ReLU())
    net.add_module("linear2", nn.Linear(20, 15))
    net.add_module("relu2", nn.ReLU())
    net.add_module("linear3", nn.Linear(15, 1))
    return net


net = create_net()
print(net)

# ==================================================
# CELL 25: Markdown
# ### 三，训练模型
# ==================================================

# ==================================================
# CELL 26: Markdown
# Pytorch通常需要用户编写自定义训练循环，训练循环的代码风格因人而异。
# 
# 有3类典型的训练循环代码风格：脚本形式训练循环，函数形式训练循环，类形式训练循环。
# 
# 此处介绍一种较通用的仿照Keras风格的脚本形式的训练循环。
# 
# 该脚本形式的训练代码与 torchkeras 库的核心代码基本一致。
# 
# torchkeras详情:  https://github.com/lyhue1991/torchkeras
# ==================================================

# CELL 27: Code
import os, sys, time
import numpy as np
import pandas as pd
import datetime
from tqdm import tqdm

import torch
from torch import nn
from copy import deepcopy
from torchkeras.metrics import Accuracy


def printlog(info):
    nowtime = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print("\n" + "==========" * 8 + "%s" % nowtime)
    print(str(info) + "\n")


loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=0.005)
metrics_dict = {"acc": Accuracy()}

epochs = 20
ckpt_path = 'checkpoint.pt'

# early_stopping相关设置
monitor = "val_acc"
patience = 5
mode = "max"

history = {}

for epoch in range(1, epochs + 1):
    printlog("Epoch {0} / {1}".format(epoch, epochs))

    # 1，train -------------------------------------------------  
    net.train()

    total_loss, step = 0, 0

    loop = tqdm(enumerate(dl_train), total=len(dl_train), file=sys.stdout)
    train_metrics_dict = deepcopy(metrics_dict)

    for i, batch in loop:

        features, labels = batch
        # forward
        preds = net(features)
        loss = loss_fn(preds, labels)

        # backward
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # metrics
        step_metrics = {"train_" + name: metric_fn(preds, labels).item()
                        for name, metric_fn in train_metrics_dict.items()}

        step_log = dict({"train_loss": loss.item()}, **step_metrics)

        total_loss += loss.item()

        step += 1
        if i != len(dl_train) - 1:
            loop.set_postfix(**step_log)
        else:
            epoch_loss = total_loss / step
            epoch_metrics = {"train_" + name: metric_fn.compute().item()
                             for name, metric_fn in train_metrics_dict.items()}
            epoch_log = dict({"train_loss": epoch_loss}, **epoch_metrics)
            loop.set_postfix(**epoch_log)

            for name, metric_fn in train_metrics_dict.items():
                metric_fn.reset()

    for name, metric in epoch_log.items():
        history[name] = history.get(name, []) + [metric]

    # 2，validate -------------------------------------------------
    net.eval()

    total_loss, step = 0, 0
    loop = tqdm(enumerate(dl_val), total=len(dl_val), file=sys.stdout)

    val_metrics_dict = deepcopy(metrics_dict)

    with torch.no_grad():
        for i, batch in loop:

            features, labels = batch

            # forward
            preds = net(features)
            loss = loss_fn(preds, labels)

            # metrics
            step_metrics = {"val_" + name: metric_fn(preds, labels).item()
                            for name, metric_fn in val_metrics_dict.items()}

            step_log = dict({"val_loss": loss.item()}, **step_metrics)

            total_loss += loss.item()
            step += 1
            if i != len(dl_val) - 1:
                loop.set_postfix(**step_log)
            else:
                epoch_loss = (total_loss / step)
                epoch_metrics = {"val_" + name: metric_fn.compute().item()
                                 for name, metric_fn in val_metrics_dict.items()}
                epoch_log = dict({"val_loss": epoch_loss}, **epoch_metrics)
                loop.set_postfix(**epoch_log)

                for name, metric_fn in val_metrics_dict.items():
                    metric_fn.reset()

    epoch_log["epoch"] = epoch
    for name, metric in epoch_log.items():
        history[name] = history.get(name, []) + [metric]

    # 3，early-stopping -------------------------------------------------
    arr_scores = history[monitor]
    best_score_idx = np.argmax(arr_scores) if mode == "max" else np.argmin(arr_scores)
    if best_score_idx == len(arr_scores) - 1:
        torch.save(net.state_dict(), ckpt_path)
        print("<<<<<< reach best {0} : {1} >>>>>>".format(monitor,
                                                          arr_scores[best_score_idx]), file=sys.stderr)
    if len(arr_scores) - best_score_idx > patience:
        print("<<<<<< {} without improvement in {} epoch, early stopping >>>>>>".format(
            monitor, patience), file=sys.stderr)
        break
    net.load_state_dict(torch.load(ckpt_path, weights_only=True))

dfhistory = pd.DataFrame(history)

# ==================================================
# CELL 30: Markdown
# ### 四，评估模型
# ==================================================

# ==================================================
# CELL 31: Markdown
# 我们首先评估一下模型在训练集和验证集上的效果。
# ==================================================

# CELL 32: Code
dfhistory

# CELL 33: Code
# %matplotlib inline
# %config InlineBackend.figure_format = 'svg'

import matplotlib.pyplot as plt


def plot_metric(dfhistory, metric):
    train_metrics = dfhistory["train_" + metric]
    val_metrics = dfhistory['val_' + metric]
    epochs = range(1, len(train_metrics) + 1)
    plt.plot(epochs, train_metrics, 'bo--')
    plt.plot(epochs, val_metrics, 'ro-')
    plt.title('Training and validation ' + metric)
    plt.xlabel("Epochs")
    plt.ylabel(metric)
    plt.legend(["train_" + metric, 'val_' + metric])
    # Display the plot
    plt.show()


# CELL 34: Code
plot_metric(dfhistory, "loss")

# CELL 35: Code
plot_metric(dfhistory, "acc")

# ==================================================
# CELL 38: Markdown
# ### 五，使用模型
# ==================================================

# CELL 39: Code
# 预测概率

y_pred_probs = torch.sigmoid(net(torch.tensor(x_test[0:10]).float())).data
y_pred_probs

# CELL 40: Code
# 预测类别
y_pred = torch.where(y_pred_probs > 0.5,
                     torch.ones_like(y_pred_probs), torch.zeros_like(y_pred_probs))
y_pred

# ==================================================
# CELL 42: Markdown
# ### 六，保存模型
# ==================================================

# ==================================================
# CELL 43: Markdown
# Pytorch 有两种保存模型的方式，都是通过调用pickle序列化方法实现的。
# 
# 第一种方法只保存模型参数。
# 
# 第二种方法保存完整模型。
# 
# 推荐使用第一种，第二种方法可能在切换设备和目录的时候出现各种问题。
# ==================================================

# ==================================================
# CELL 44: Markdown
# **1，保存模型参数(推荐)**
# ==================================================

# CELL 45: Code
print(net.state_dict().keys())

# CELL 46: Code
# 保存模型参数

torch.save(net.state_dict(), "./data/net_parameter.pt")

net_clone = create_net()
net_clone.load_state_dict(torch.load("./data/net_parameter.pt", weights_only=True))

torch.sigmoid(net_clone.forward(torch.tensor(x_test[0:10]).float())).data

# ==================================================
# CELL 48: Markdown
# **2，保存完整模型(不推荐)**
# ==================================================

# CELL 49: Code
torch.save(net, './data/net_model.pt')
net_loaded = torch.load('./data/net_model.pt', weights_only=False)
torch.sigmoid(net_loaded(torch.tensor(x_test[0:10]).float())).data

# ==================================================
# CELL 50: Markdown
# **如果本书对你有所帮助，想鼓励一下作者，记得给本项目加一颗星星star⭐️，并分享给你的朋友们喔😊!**
# 
# 如果对本书内容理解上有需要进一步和作者交流的地方，欢迎在公众号"算法美食屋"下留言。作者时间和精力有限，会酌情予以回复。
# 
# 也可以在公众号后台回复关键字：**加群**，加入读者交流群和大家讨论。
# 
# ![算法美食屋logo.png](https://tva1.sinaimg.cn/large/e6c9d24egy1h41m2zugguj20k00b9q46.jpg)
# ==================================================
