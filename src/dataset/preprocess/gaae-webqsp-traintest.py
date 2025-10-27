import os
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv
from tqdm import tqdm
from torch_geometric.data import Data
from datasets import load_dataset, concatenate_datasets
from src.utils.lm_modeling import load_model, load_text2embedding

model_name = 'sbert'
# 设置路径
path_graphs = '/root/G-Retriever-main/dataset/webqsp/graphs'
model_save_path = 'GAAE_model_final-webqsp.pth'
best_model_save_path = 'GAAE_model_best-webqsp.pth'
embedding_save_path = 'dataset/webqsp/gaae_embeddings'
question_embedding_save_path = 'dataset/webqsp/gaae_question_embeddings'

loss_log_path = 'training_and_test_loss.txt'
split_path = '/root/G-Retriever-main/dataset/webqsp/split'


# 从索引文件加载图数据
def load_graph_data():
    graph_files = [os.path.join(path_graphs, f) for f in os.listdir(path_graphs) if f.endswith('.pt')]
    return graph_files


def load_indices(file_path):
    with open(file_path, 'r') as f:
        indices = [int(line.strip()) for line in f]
    return indices


def split_dataset(graph_files):
    train_indices = load_indices(os.path.join(split_path, 'train_indices.txt'))
    val_indices = load_indices(os.path.join(split_path, 'val_indices.txt'))
    test_indices = load_indices(os.path.join(split_path, 'test_indices.txt'))

    # 处理 val_indices
    adjusted_val_indices = []
    for i in val_indices:
        if i == 2937:
            continue  # 跳过索引 2937
        elif i > 2937:
            adjusted_val_indices.append(i - 1)  # 索引超过 2937 的减 1
        else:
            adjusted_val_indices.append(i)  # 保留其他索引

    # 处理 val_indices
    adjusted_test_indices = []
    for i in test_indices:
        if i > 2937:
            adjusted_test_indices.append(i - 1)  # 索引超过 2937 的减 1
        else:
            adjusted_test_indices.append(i)  # 保留其他索引

    # 构造文件列表
    train_files = [graph_files[i] for i in train_indices]
    val_files = [graph_files[i] for i in adjusted_val_indices]
    test_files = [graph_files[i] for i in adjusted_test_indices]

    return train_files, val_files, test_files


class GAAE(nn.Module):
    def __init__(self, input_dim=1024, hidden_dim=1024, output_dim=1024, num_heads=4):
        super(GAAE, self).__init__()
        # 编码器部分
        self.encoder_gat1 = GATConv(input_dim, hidden_dim, heads=num_heads, concat=False)
        self.dropout1 = nn.Dropout(p=0.2)
        self.encoder_gat2 = GATConv(hidden_dim, hidden_dim, heads=num_heads, concat=False)
        self.dropout2 = nn.Dropout(p=0.2)
        self.encoder_gat3 = GATConv(hidden_dim, output_dim, heads=num_heads, concat=False)
        self.batch_norm = nn.BatchNorm1d(output_dim)

        # 添加线性层来进行维度匹配
        self.linear_skip1 = nn.Linear(input_dim, hidden_dim)
        self.linear_skip2 = nn.Linear(hidden_dim, output_dim)

        # 解码器部分
        self.decoder_gat1 = GATConv(output_dim, hidden_dim, heads=num_heads, concat=False)
        self.dropout3 = nn.Dropout(p=0.2)
        self.decoder_gat2 = GATConv(hidden_dim, hidden_dim, heads=num_heads, concat=False)
        self.dropout4 = nn.Dropout(p=0.2)
        self.decoder_gat3 = GATConv(hidden_dim, input_dim, heads=1, concat=False)

        # 同样添加线性层进行维度匹配
        self.linear_skip3 = nn.Linear(output_dim, hidden_dim)
        self.linear_skip4 = nn.Linear(hidden_dim, input_dim)

        # 激活函数
        self.relu = nn.ReLU()

    def encode(self, x, edge_index):
        x1 = self.relu(self.encoder_gat1(x, edge_index))
        x1 = self.dropout1(x1)
        x1_skip = self.linear_skip1(x)
        x2 = self.relu(self.encoder_gat2(x1 + x1_skip, edge_index))
        x2 = self.dropout2(x2)
        x2_skip = self.linear_skip2(x1_skip)
        node_embeddings = self.encoder_gat3(x2 + x2_skip, edge_index)
        node_embeddings = self.batch_norm(node_embeddings)
        return node_embeddings

    def decode(self, latent, edge_index):
        x1 = self.relu(self.decoder_gat1(latent, edge_index))
        x1 = self.dropout3(x1)
        x1_skip = self.linear_skip3(latent)
        x2 = self.relu(self.decoder_gat2(x1 + x1_skip, edge_index))
        x2 = self.dropout4(x2)
        x2_skip = self.linear_skip4(x1_skip)
        reconstructed_x = self.decoder_gat3(x2 + x2_skip, edge_index)
        return reconstructed_x

    def forward(self, x, edge_index):
        latent = self.encode(x, edge_index)
        reconstructed_x = self.decode(latent, edge_index)
        pred_adj_matrix = torch.sigmoid(torch.matmul(latent, latent.T))
        pred_adj_matrix = torch.clamp(pred_adj_matrix, min=1e-7, max=1 - 1e-7)
        return latent, reconstructed_x, pred_adj_matrix


def train_and_evaluate(train_files, val_files):
    train_loader = DataLoader(train_files, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_files, batch_size=1, shuffle=False)

    model = GAAE(input_dim=1024, hidden_dim=1024, output_dim=1024).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)  # 使用AdamW优化器
    criterion_l2 = nn.MSELoss()
    criterion_bce = nn.BCELoss()

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-6)
    feature_loss_weight = 1.0
    structure_loss_weight = 1.0
    best_val_loss = float('inf')

    with open(loss_log_path, 'w') as log_file:
        log_file.write(
            "Epoch\tTrain Total Loss\tTrain Feature Loss\tTrain Structure Loss\tVal Total Loss\tVal Feature Loss\tVal Structure Loss\n")

        for epoch in range(30):
            model.train()
            total_loss = 0
            total_feature_loss = 0
            total_structure_loss = 0

            for batch in tqdm(train_loader, desc=f'Epoch {epoch + 1}'):
                # 加载数据对象
                graph_file = batch[0]
                data = torch.load(graph_file).to(device)

                optimizer.zero_grad()

                latent, reconstructed_x, pred_adj_matrix = model(data.x, data.edge_index)

                feature_loss = criterion_l2(reconstructed_x, data.x)
                target_adj_matrix = torch.zeros_like(pred_adj_matrix, device=device)
                target_adj_matrix[data.edge_index[0], data.edge_index[1]] = 1
                structure_loss = criterion_bce(pred_adj_matrix, target_adj_matrix)

                # 确保损失值有效
                if not torch.isnan(feature_loss) and not torch.isnan(structure_loss):
                    loss = feature_loss_weight * feature_loss + structure_loss_weight * structure_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()

                    total_feature_loss += feature_loss.item()
                    total_structure_loss += structure_loss.item()
                    total_loss += loss.item()

            scheduler.step()

            train_total_loss = total_loss / len(train_loader)
            train_feature_loss = total_feature_loss / len(train_loader)
            train_structure_loss = total_structure_loss / len(train_loader)

            print(
                f'Epoch {epoch + 1}, Train Total Loss: {train_total_loss:.4f}, Feature Loss: {train_feature_loss:.4f}, Structure Loss: {train_structure_loss:.4f}')

            val_total_loss, val_feature_loss, val_structure_loss = test_model(model, val_loader, feature_loss_weight,
                                                                              structure_loss_weight)

            log_file.write(
                f"{epoch + 1}\t{train_total_loss:.4f}\t{train_feature_loss:.4f}\t{train_structure_loss:.4f}\t{val_total_loss:.4f}\t{val_feature_loss:.4f}\t{val_structure_loss:.4f}\n")

            if val_total_loss < best_val_loss:
                best_val_loss = val_total_loss
                torch.save(model.state_dict(), best_model_save_path)
                print(f"New best model saved with val loss {best_val_loss:.4f}")

        torch.save(model.state_dict(), model_save_path)
        print("Final model saved.")


def test_model(model, test_loader, feature_loss_weight, structure_loss_weight):
    model.eval()
    total_loss = 0
    total_feature_loss = 0
    total_structure_loss = 0
    criterion_l2 = nn.MSELoss()
    criterion_bce = nn.BCELoss()

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            # 加载数据对象
            graph_file = batch[0]
            data = torch.load(graph_file).to(device)

            latent, reconstructed_x, pred_adj_matrix = model(data.x, data.edge_index)

            feature_loss = criterion_l2(reconstructed_x, data.x)
            total_feature_loss += feature_loss.item()

            target_adj_matrix = torch.zeros_like(pred_adj_matrix, device=device)
            target_adj_matrix[data.edge_index[0], data.edge_index[1]] = 1
            structure_loss = criterion_bce(pred_adj_matrix, target_adj_matrix)
            total_structure_loss += structure_loss.item()

            loss = feature_loss_weight * feature_loss + structure_loss_weight * structure_loss
            total_loss += loss.item()

    test_total_loss = total_loss / len(test_loader)
    test_feature_loss = total_feature_loss / len(test_loader)
    test_structure_loss = total_structure_loss / len(test_loader)

    print(
        f'Test Total Loss: {test_total_loss:.4f}, Feature Loss: {test_feature_loss:.4f}, Structure Loss: {test_structure_loss:.4f}')

    return test_total_loss, test_feature_loss, test_structure_loss


def save_gaae_embeddings(graph_files):
    model = GAAE(input_dim=1024, hidden_dim=1024, output_dim=1024).to(device)
    model.load_state_dict(torch.load(best_model_save_path))
    model.eval()

    os.makedirs(embedding_save_path, exist_ok=True)

    for graph_file in tqdm(graph_files, desc="Generating GAAE embeddings"):
        graph_data = torch.load(graph_file).to(device)
        with torch.no_grad():
            graph_embedding = model.encode(graph_data.x, graph_data.edge_index)

        image_id = os.path.splitext(os.path.basename(graph_file))[0]
        save_path = os.path.join(embedding_save_path, f"{image_id}_gaae.pt")
        torch.save(graph_embedding, save_path)


def save_gaae_question_embeddings():
    model = GAAE(input_dim=1024, hidden_dim=1024, output_dim=1024).to(device)
    model.load_state_dict(torch.load(best_model_save_path))
    model.eval()
    os.makedirs(question_embedding_save_path, exist_ok=True)

    dataset = load_dataset("rmanluo/RoG-webqsp")
    dataset = concatenate_datasets([dataset['train'], dataset['validation'], dataset['test']])
    questions = [i['question'] for i in dataset]

    modeltext2, tokenizer, text2embed_device = load_model[model_name]()
    text2embedding = load_text2embedding[model_name]

    for index in tqdm(range(len(questions)), desc="Generating GAAE question embeddings"):
        question = [questions[index], questions[index]]
        # print('question:', question)
        x = text2embedding(modeltext2, tokenizer, text2embed_device, question)
        x = x.to(device)

        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        # print('edge_index:', edge_index)
        with torch.no_grad():
            graph_embedding = model.encode(x, edge_index)

        save_path = os.path.join(question_embedding_save_path, f"{index}_gaae.pt")
        torch.save(graph_embedding, save_path)


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # # # 加载数据并划分为训练集、验证集和测试集
    # graph_files = load_graph_data()
    # train_files, val_files, test_files = split_dataset(graph_files)
    # #
    # # # 训练模型并评价
    # train_and_evaluate(train_files, val_files)
    #
    # # 生成图像的GAAE嵌入表示
    # save_gaae_embeddings(graph_files)

    save_gaae_question_embeddings()
