#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
随机从输入文件中抽取指定数量的实体并保存到新文件
"""

import json
import random
import os

def sample_entities(input_file, output_file, sample_size=100):
    """
    从输入文件中随机抽取指定数量的实体并保存到输出文件
    
    Args:
        input_file (str): 输入文件路径
        output_file (str): 输出文件路径
        sample_size (int): 要抽取的实体数量
    """
    # 确保输入文件存在
    if not os.path.exists(input_file):
        print(f"错误: 输入文件 {input_file} 不存在")
        return False
    
    try:
        # 读取输入文件
        with open(input_file, 'r', encoding='utf-8') as f:
            entities = json.load(f)
        
        print(f"成功读取 {len(entities)} 个实体")
        
        # 如果实体数量小于要抽取的数量，则使用全部实体
        if len(entities) <= sample_size:
            sampled_entities = entities
            print(f"警告: 输入文件中的实体数量 ({len(entities)}) 小于或等于要抽取的数量 ({sample_size})，将使用全部实体")
        else:
            # 随机抽取指定数量的实体
            sampled_entities = random.sample(entities, sample_size)
            print(f"已随机抽取 {sample_size} 个实体")
        
        # 确保输出目录存在
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 写入输出文件
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(sampled_entities, f, ensure_ascii=False, indent=2)
        
        print(f"已成功将抽取的实体保存到 {output_file}")
        return True
    
    except Exception as e:
        print(f"处理过程中出错: {e}")
        return False

if __name__ == "__main__":
    # 定义输入和输出文件路径
    input_file = r"c:\Users\Administrator\Desktop\astroWeaver\data\input\test_data\input_enetity_all.json"
    output_file = r"c:\Users\Administrator\Desktop\astroWeaver\data\input\test_data\input_entity_test.json"
    
    # 执行抽样
    success = sample_entities(input_file, output_file, 100)
    
    if success:
        print("抽样完成!")
    else:
        print("抽样失败!")