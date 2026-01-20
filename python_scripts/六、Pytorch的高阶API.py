#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件名: 六、Pytorch的高阶API.py
描述: PyTorch教程 - 六、Pytorch的高阶API
     本文件从Jupyter Notebook转换而来，包含相关示例代码和说明
作者: 从Jupyter Notebook转换
日期: 2026-01-20
"""

# Converted from Jupyter Notebook: 六、Pytorch的高阶API.ipynb


# ==================================================
# CELL 0: Markdown
# # 六、Pytorch的高阶API
# 
# Pytorch没有官方的高阶API。一般通过nn.Module来构建模型并编写自定义训练循环。
# 
# 为了更加方便地训练模型，作者编写了仿keras的Pytorch模型接口：torchkeras.KerasModel， 作为Pytorch的高阶API。
# 
# 本章我们主要详细介绍Pytorch的高阶API如下相关的内容。
# 
# * 构建模型的3种方法(继承nn.Module基类，使用nn.Sequential，辅助应用模型容器)
# 
# * 训练模型的3种方法(脚本风格，函数风格，torchkeras类风格)
# 
# * 使用GPU训练模型(线性回归范例，图像分类范例)
# ==================================================

# ==================================================
# CELL 1: Markdown
# **如果本书对你有所帮助，想鼓励一下作者，记得给本项目加一颗星星star⭐️，并分享给你的朋友们喔😊!**
# 
# 如果对本书内容理解上有需要进一步和作者交流的地方，欢迎在公众号"算法美食屋"下留言。作者时间和精力有限，会酌情予以回复。
# 
# 也可以在公众号后台回复关键字：**加群**，加入读者交流群和大家讨论。
# 
# ![算法美食屋logo.png](https://tva1.sinaimg.cn/large/e6c9d24egy1h41m2zugguj20k00b9q46.jpg)
# ==================================================
