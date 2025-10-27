import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data, DataLoader


# 定义 Graph Autoencoder (GAE)
class GCNEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GCNEncoder, self).__init__()
        # 使用两层 GCN 作为编码器
        self.conv1 = GCNConv(in_channels, hidden_channels)  # 第一层 GCN
        self.conv2 = GCNConv(hidden_channels, out_channels)  # 第二层 GCN

    def forward(self, x, edge_index):
        # 第一层 GCN
        x = F.relu(self.conv1(x, edge_index))  # 激活函数为 ReLU
        # 第二层 GCN 输出嵌入
        z = self.conv2(x, edge_index)
        return z  # 输出嵌入 Z


class GraphAutoencoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GraphAutoencoder, self).__init__()
        # 编码器
        self.encoder = GCNEncoder(in_channels, hidden_channels, out_channels)

    def forward(self, x, edge_index):
        # 编码过程
        z = self.encoder(x, edge_index)  # 得到节点的低维嵌入 Z
        # 解码过程：重构邻接矩阵（内积解码） 换成MLP


        adj_pred = torch.sigmoid(torch.matmul(z, z.t()))  # 计算内积，得到重构邻接矩阵
        return z, adj_pred  # 返回嵌入 Z 和重构的邻接矩阵 adj_pred


# 模拟多个图数据
def create_graph_data(num_graphs, num_nodes, num_features):
    graphs = []
    for _ in range(num_graphs):
        # 随机生成节点特征
        x = torch.randn(num_nodes, num_features)  # 随机特征
        # 随机生成边（简单示例：环状连接）
        edge_index = torch.tensor([
            list(range(num_nodes)),
            list(range(1, num_nodes)) + [0]
        ], dtype=torch.long)  # 环状连接
        # 构造图数据
        data = Data(x=x, edge_index=edge_index)
        graphs.append(data)
    return graphs


# 超参数
in_channels = 16  # 输入特征维度
hidden_channels = 8  # 隐藏层维度
out_channels = 4  # 嵌入维度
num_graphs = 10  # 图的数量
num_nodes = 6  # 每个图的节点数
num_features = 16  # 每个节点的特征维度
batch_size = 2  # 每批处理的图数量
epochs = 50  # 训练轮数
learning_rate = 0.01  # 学习率

# 创建图数据
graphs = create_graph_data(num_graphs, num_nodes, num_features)
data_loader = DataLoader(graphs, batch_size=batch_size, shuffle=True)

# 初始化模型
model = GraphAutoencoder(in_channels, hidden_channels, out_channels)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.MSELoss()  # 损失函数

# 模拟训练
for epoch in range(epochs):
    model.train()
    epoch_loss = 0
    for batch in data_loader:
        optimizer.zero_grad()

        # 前向传播
        z, adj_pred = model(batch.x, batch.edge_index)

        # xuy邻接矩阵确保自环（self - loop）
        # 构造原始邻接矩阵 (需要根据 edge_index 构造)
        adj_matrix = torch.zeros(batch.num_nodes, batch.num_nodes)
        adj_matrix[batch.edge_index[0], batch.edge_index[1]] = 1  # 构造邻接矩阵


        # 计算损失
        loss = criterion(adj_pred, adj_matrix)
        epoch_loss += loss.item()

        # 反向传播
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}")
