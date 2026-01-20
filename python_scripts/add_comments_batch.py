#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件名: add_comments_batch.py
描述: 批量为PyTorch教程项目中的所有Python文件添加详细的中文注释
     包括文件头注释、函数说明、方法说明等
作者: AI助手
日期: 2026-01-20
"""

import os
import re
from pathlib import Path


class PyTorchCommentAdder:
    """为PyTorch教程代码添加中文注释的工具类"""
    
    def __init__(self, base_dir):
        """
        初始化注释添加器
        
        参数:
            base_dir (str): 项目根目录路径
        """
        self.base_dir = Path(base_dir)
        self.processed_files = []
        self.skipped_files = []
        
        # 常用PyTorch函数和方法的中文说明
        self.common_functions = {
            # 张量创建函数
            'torch.tensor': '根据数据创建张量，可指定数据类型和设备',
            'torch.zeros': '创建全零张量',
            'torch.ones': '创建全一张量',
            'torch.rand': '创建随机张量(0-1均匀分布)',
            'torch.randn': '创建随机张量(标准正态分布)',
            'torch.arange': '创建等差数列张量',
            'torch.linspace': '创建线性间隔的张量',
            'torch.eye': '创建单位矩阵',
            
            # 张量操作
            '.view()': '改变张量形状(要求内存连续)',
            '.reshape()': '改变张量形状(自动处理内存)',
            '.transpose()': '转置张量的两个维度',
            '.permute()': '重新排列张量的维度',
            '.squeeze()': '压缩维度为1的维度',
            '.unsqueeze()': '在指定位置增加维度',
            '.cat()': '沿指定维度拼接张量',
            '.stack()': '沿新维度堆叠张量',
            '.split()': '将张量分割成多个块',
            
            # 数学运算
            'torch.add': '张量加法',
            'torch.sub': '张量减法',
            'torch.mul': '张量乘法(逐元素)',
            'torch.div': '张量除法',
            'torch.matmul': '矩阵乘法',
            'torch.mm': '矩阵乘法(2D)',
            'torch.bmm': '批量矩阵乘法(3D)',
            
            # 神经网络层
            'nn.Linear': '全连接层(线性变换)',
            'nn.Conv2d': '2维卷积层',
            'nn.MaxPool2d': '2维最大池化层',
            'nn.AvgPool2d': '2维平均池化层',
            'nn.BatchNorm2d': '2维批归一化层',
            'nn.Dropout': 'Dropout正则化层',
            'nn.ReLU': 'ReLU激活函数',
            'nn.Sigmoid': 'Sigmoid激活函数',
            'nn.Softmax': 'Softmax激活函数',
            
            # 损失函数
            'nn.MSELoss': '均方误差损失(回归)',
            'nn.CrossEntropyLoss': '交叉熵损失(分类)',
            'nn.BCELoss': '二元交叉熵损失',
            'nn.NLLLoss': '负对数似然损失',
            
            # 优化器
            'torch.optim.SGD': '随机梯度下降优化器',
            'torch.optim.Adam': 'Adam优化器',
            'torch.optim.RMSprop': 'RMSprop优化器',
            
            # 数据加载
            'DataLoader': '数据加载器，按批次迭代数据',
            'Dataset': '数据集抽象类，定义数据访问接口',
            'TensorDataset': '张量数据集，将多个张量封装为数据集',
            
            # 自动微分
            '.backward()': '反向传播计算梯度',
            '.grad': '张量的梯度属性',
            'torch.no_grad()': '上下文管理器，禁用梯度计算',
            'requires_grad': '是否需要计算梯度的标志',
            
            # 模型相关
            '.forward()': '模型的前向传播方法',
            '.train()': '设置模型为训练模式',
            '.eval()': '设置模型为评估模式',
            '.parameters()': '返回模型的所有参数',
            '.state_dict()': '返回模型状态字典',
            'torch.save()': '保存模型或张量',
            'torch.load()': '加载模型或张量',
        }
    
    def add_file_header(self, file_path, content):
        """
        为Python文件添加文件头注释
        
        参数:
            file_path (Path): 文件路径对象
            content (str): 文件原始内容
            
        返回:
            str: 添加了文件头的新内容
        """
        # 检查是否已有文件头
        if content.startswith('#!/usr/bin/env python') or content.startswith('"""'):
            return content
        
        # 提取文件主题
        filename = file_path.name
        topic = self.extract_topic_from_filename(filename)
        
        header = f'''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件名: {filename}
描述: PyTorch教程 - {topic}
     本文件从Jupyter Notebook转换而来，包含相关示例代码和说明
作者: 从Jupyter Notebook转换
日期: 2026-01-20
"""

'''
        return header + content
    
    def extract_topic_from_filename(self, filename):
        """
        从文件名提取主题
        
        参数:
            filename (str): 文件名
            
        返回:
            str: 主题描述
        """
        # 移除.py后缀
        name = filename.replace('.py', '')
        
        # 提取主题部分
        if ',' in name:
            parts = name.split(',', 1)
            if len(parts) > 1:
                return parts[1]
        
        return name
    
    def add_inline_comments(self, content):
        """
        为代码添加行内注释，解释常用函数和方法
        
        参数:
            content (str): 原始代码内容
            
        返回:
            str: 添加了注释的代码内容
        """
        lines = content.split('\n')
        new_lines = []
        
        for line in lines:
            # 检查是否需要添加注释
            commented_line = line
            
            # 检查常用函数
            for func_name, description in self.common_functions.items():
                if func_name in line and not line.strip().startswith('#'):
                    # 如果行尾没有注释，添加注释
                    if '#' not in line.split(func_name)[-1]:
                        # 保持缩进，在行尾添加注释
                        if line.rstrip().endswith(',') or line.rstrip().endswith('('):
                            commented_line = line
                        else:
                            indent = len(line) - len(line.lstrip())
                            if len(line.rstrip()) > 0:
                                commented_line = line.rstrip() + f'  # {description}'
                    break
            
            new_lines.append(commented_line)
        
        return '\n'.join(new_lines)
    
    def process_file(self, file_path):
        """
        处理单个Python文件
        
        参数:
            file_path (Path): 文件路径对象
            
        返回:
            bool: 处理是否成功
        """
        try:
            # 读取文件内容
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 跳过已处理的文件
            if '描述: PyTorch教程' in content or '文件名:' in content[:500]:
                print(f"跳过已处理文件: {file_path.name}")
                self.skipped_files.append(file_path.name)
                return False
            
            # 添加文件头
            new_content = self.add_file_header(file_path, content)
            
            # 注意：不自动添加行内注释，因为可能会影响代码结构
            # 如需要可以取消下面这行的注释
            # new_content = self.add_inline_comments(new_content)
            
            # 写回文件
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            print(f"✓ 已处理: {file_path.name}")
            self.processed_files.append(file_path.name)
            return True
            
        except Exception as e:
            print(f"✗ 处理失败 {file_path.name}: {str(e)}")
            return False
    
    def process_all_files(self):
        """
        处理项目中的所有Python文件
        """
        # 获取所有.py文件
        py_files = list(self.base_dir.glob('*.py'))
        
        # 排除当前脚本本身
        py_files = [f for f in py_files if f.name != 'add_comments_batch.py' 
                    and f.name != 'convert_notebooks.py'
                    and f.name != 'create_mock_dataset.py']
        
        print(f"找到 {len(py_files)} 个Python文件待处理\n")
        
        # 处理每个文件
        for py_file in sorted(py_files):
            self.process_file(py_file)
        
        # 打印总结
        print(f"\n{'='*60}")
        print(f"处理完成!")
        print(f"成功处理: {len(self.processed_files)} 个文件")
        print(f"跳过文件: {len(self.skipped_files)} 个文件")
        print(f"{'='*60}")


def print_common_functions_guide():
    """打印常用PyTorch函数和方法速查指南"""
    guide = """
    
╔══════════════════════════════════════════════════════════════════════════════╗
║                     PyTorch 常用函数和方法速查指南                             ║
╚══════════════════════════════════════════════════════════════════════════════╝

【1. 张量创建】
  • torch.tensor()      - 根据数据创建张量，可指定数据类型和设备
  • torch.zeros()       - 创建全零张量
  • torch.ones()        - 创建全一张量
  • torch.rand()        - 创建随机张量(0-1均匀分布)
  • torch.randn()       - 创建随机张量(标准正态分布)
  • torch.arange()      - 创建等差数列张量
  • torch.eye()         - 创建单位矩阵

【2. 张量形状操作】
  • .view(shape)        - 改变张量形状(要求内存连续)
  • .reshape(shape)     - 改变张量形状(自动处理内存不连续)
  • .transpose(d1, d2)  - 转置指定的两个维度
  • .permute(*dims)     - 重新排列所有维度
  • .squeeze()          - 压缩维度为1的维度
  • .unsqueeze(dim)     - 在指定位置增加维度

【3. 张量拼接与分割】
  • torch.cat(tensors, dim)   - 沿指定维度拼接张量
  • torch.stack(tensors, dim) - 沿新维度堆叠张量
  • .split(size, dim)         - 将张量分割成多个块

【4. 数学运算】
  • torch.add(a, b)     - 张量加法
  • torch.matmul(a, b)  - 矩阵乘法(支持批量和广播)
  • torch.mm(a, b)      - 矩阵乘法(仅2D矩阵)
  • torch.sum()         - 求和
  • torch.mean()        - 求平均值

【5. 神经网络层】
  • nn.Linear(in, out)  - 全连接层
  • nn.Conv2d()         - 2D卷积层
  • nn.MaxPool2d()      - 2D最大池化层
  • nn.BatchNorm2d()    - 批归一化层
  • nn.Dropout(p)       - Dropout层
  • nn.ReLU()           - ReLU激活函数

【6. 损失函数】
  • nn.MSELoss()        - 均方误差损失(回归任务)
  • nn.CrossEntropyLoss() - 交叉熵损失(多分类任务)
  • nn.BCELoss()        - 二元交叉熵损失(二分类任务)

【7. 优化器】
  • optim.SGD()         - 随机梯度下降
  • optim.Adam()        - Adam优化器(推荐)
  • optim.RMSprop()     - RMSprop优化器

【8. 数据处理】
  • Dataset             - 数据集抽象类
  • DataLoader          - 数据加载器，支持批处理、打乱、多进程
  • TensorDataset       - 简单的张量数据集

【9. 自动微分】
  • .backward()         - 反向传播计算梯度
  • .grad               - 访问梯度
  • torch.no_grad()     - 临时禁用梯度计算
  • requires_grad=True  - 标记需要计算梯度

【10. 模型操作】
  • .forward()          - 前向传播
  • .train()            - 训练模式
  • .eval()             - 评估模式
  • .parameters()       - 获取所有参数
  • torch.save()        - 保存模型
  • torch.load()        - 加载模型

"""
    print(guide)


if __name__ == '__main__':
    # 设置项目根目录
    base_directory = r'd:\LLM\Code\eat_pytorch_in_20_days'
    
    # 打印常用函数速查指南
    print_common_functions_guide()
    
    # 创建注释添加器
    adder = PyTorchCommentAdder(base_directory)
    
    # 处理所有文件
    adder.process_all_files()
    
    print("\n提示: 所有文件已添加文件头注释!")
    print("如需为特定代码段添加详细注释，请手动编辑相应文件。")
    print("\n建议查看的重点文件:")
    print("  • 2-1,张量数据结构.py - 已添加详细注释示例")
    print("  • 5-1,Dataset和DataLoader.py")
    print("  • 6-1,构建模型的3种方法.py")
