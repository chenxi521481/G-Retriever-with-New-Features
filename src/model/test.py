# import torch
# import numpy as np
# import random
#
# batch_size = 8
#
# # 初始化单位矩阵
# identity_matrix = torch.eye(batch_size)  # 直接创建对角矩阵
# print("identity_matrix:", identity_matrix)
#
# # 转换为 NumPy 数组
# np_shuffled_identity_matrix = identity_matrix.numpy()
#
# # 构建平衡矩阵
# balanced_identity_matrix = []
#
# for row in np_shuffled_identity_matrix:
#     # 找到值为 1 的索引
#     index_1 = np.where(row == 1)[0][0]
#
#     # 初始化目标数组并加入第一个索引
#     target_array = [index_1]
#
#     # 随机添加直到长度为 3
#     while len(target_array) < 3:
#         random_integer = random.randint(0, batch_size - 1)
#         if random_integer not in target_array:
#             target_array.append(random_integer)
#
#     # 打乱目标数组顺序
#     np.random.shuffle(target_array)
#
#     # 添加对应值到平衡矩阵
#     balanced_identity_matrix.append([row[j] for j in target_array])
#
# print("balanced_identity_matrix:", balanced_identity_matrix)
# import torch
#
# # 假设的数据
# batch_size = 3
# embed_dim = 4
#
# # pooled_align_embeds (shape: [batch_size, embed_dim])
# pooled_align_embeds = torch.tensor([[1.0, 2.0, 3.0, 4.0],
#                                    [5.0, 6.0, 7.0, 8.0],
#                                    [9.0, 10.0, 11.0, 12.0]])
#
# # graph_embeds (shape: [batch_size, embed_dim])
# graph_embeds = torch.tensor([[13.0, 14.0, 15.0, 16.0],
#                             [17.0, 18.0, 19.0, 20.0],
#                             [21.0, 22.0, 23.0, 24.0]])
#
# # 扩展维度
# pooled_align_embeds_expanded = pooled_align_embeds.unsqueeze(1)  # [batch_size, 1, embed_dim]
# graph_embeds_expanded = graph_embeds.unsqueeze(0)  # [1, batch_size, embed_dim]
#
# # 打印扩展后的形状
# print("pooled_align_embeds_expanded shape:", pooled_align_embeds_expanded.shape)
# print("graph_embeds_expanded shape:", graph_embeds_expanded.shape)
#
# # 通过广播机制拼接特征
# combined = torch.cat([pooled_align_embeds_expanded.expand(-1, batch_size, -1),
#                       graph_embeds_expanded.expand(batch_size, -1, -1)], dim=-1)
#
# # 打印拼接后的形状
# print("combined shape:", combined.shape)
# # 调整形状以适配分类网络输入，形状 [batch_size * batch_size, 2 * embed_dim]
# combined = combined.view(-1, 2 *4)
# print(combined.shape)


import torch
import torch.nn as nn

# 模拟数据
selected_similarities = torch.tensor([
    [0.4614], [0.4788], [0.5156], [0.3538], [0.5704], [0.5687],
    [0.5293], [0.3545], [0.5118], [0.5398], [0.5273], [0.3355],
    [0.5130], [0.6414], [0.4764], [0.5091], [0.5520], [0.4647],
    [0.4818], [0.3599], [0.6414], [0.5080], [0.4951], [0.5092]
], device='cuda:0')

selected_flattened_matrix = torch.tensor([
    1., 1., 0., 0., 0., 1., 0., 0., 0., 0., 1., 1., 0., 1., 0., 0.,
    0., 0., 0., 0., 0., 1., 1., 0.
], device='cuda:0')

# 转换 selected_flattened_matrix 为整数类型
target = selected_flattened_matrix.long()  # CrossEntropyLoss 需要整数标签

# 将 selected_similarities 调整为 logits
logits = torch.cat([1 - selected_similarities, selected_similarities], dim=1)  # [N, 2]

# 定义 CrossEntropyLoss
criterion = nn.CrossEntropyLoss()

# 计算损失
loss = criterion(logits, target)
print(f"Cross-Entropy Loss: {loss.item()}")
