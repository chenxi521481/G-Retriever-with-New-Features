import contextlib
import torch.nn as nn
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch_scatter import scatter
from src.model.gnn import load_gnn_model
from peft import (
    LoraConfig,
    get_peft_model,
    # prepare_model_for_int8_training,
    prepare_model_for_kbit_training
)
import random
import wandb

from src.utils.lm_modeling import batch_size

BOS = '<s>[INST]'
EOS_USER = '[/INST]'
EOS = '</s>'

IGNORE_INDEX = -100


class GraphLLMAlign(torch.nn.Module):

    def __init__(
            self,
            args,
            **kwargs
    ):
        super().__init__()
        self.max_txt_len = args.max_txt_len
        self.max_new_tokens = args.max_new_tokens

        print('Loading LLAMA')
        kwargs = {
            "max_memory": {0: '80GiB', 1: '80GiB'},
            "device_map": "auto",
            "revision": "main",
        }

        self.tokenizer = AutoTokenizer.from_pretrained(args.llm_model_path, use_fast=False, revision=kwargs["revision"])
        self.tokenizer.pad_token_id = 0
        self.tokenizer.padding_side = 'left'

        model = AutoModelForCausalLM.from_pretrained(
            args.llm_model_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            **kwargs
        )

        if args.llm_frozen == 'True':
            print("Freezing LLAMA!")
            for name, param in model.named_parameters():
                param.requires_grad = False
        else:
            print("Training LLAMA with LORA!")
            # model = prepare_model_for_int8_training(model)
            model = prepare_model_for_kbit_training(model)
            lora_r: int = 8
            lora_alpha: int = 16
            lora_dropout: float = 0.05
            lora_target_modules = [
                "q_proj",
                "v_proj",
            ]
            config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=lora_target_modules,
                lora_dropout=lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, config)

        self.model = model
        print('Finish loading LLAMA!')

        self.graph_encoder = load_gnn_model[args.gnn_model_name](
            in_channels=args.gnn_in_dim,
            out_channels=args.gnn_hidden_dim,
            hidden_channels=args.gnn_hidden_dim,
            num_layers=args.gnn_num_layers,
            dropout=args.gnn_dropout,
            num_heads=args.gnn_num_heads,
        ).to(self.model.device)

        self.projector = nn.Sequential(
            nn.Linear(args.gnn_hidden_dim, 2048),
            nn.Sigmoid(),
            nn.Linear(2048, 4096),
        ).to(self.model.device)

        # 分类网络

        # self.image_text_matching = nn.Sequential(
        #     nn.Linear(2 * embed_dim, 2 * embed_dim),
        #     nn.LayerNorm(2 * embed_dim),
        #     nn.ReLU(),
        #     nn.Linear(2 * embed_dim, embed_dim),
        #     nn.LayerNorm(embed_dim),
        #     nn.ReLU(),
        #     nn.Linear(embed_dim, 1),
        #     nn.Sigmoid()  # 输出为 [0, 1] 的相似性分数
        # ).to(self.model.device)
        # self.embed_dim = self.batch_size * self.max_txt_len
        # self.embed_dim = 8192  # self.batch_size * self.max_txt_len
        self.embed_dim = 4096

        # 定义分类网络
        # self.image_text_matching = nn.Sequential(
        #     nn.Linear(2 * self.embed_dim, 2 * self.embed_dim),
        #     nn.BatchNorm1d(2 * self.embed_dim),
        #     nn.ReLU(),
        #     nn.Linear(2 * self.embed_dim, self.embed_dim),
        #     nn.BatchNorm1d(self.embed_dim),
        #     nn.ReLU(),
        #     nn.Linear(self.embed_dim, 1),
        #     nn.Sigmoid()  # 输出为 [0, 1] 的相似性分数
        # ).to(self.model.device)

        self.image_text_matching = nn.Sequential(
            nn.Linear(2 * self.embed_dim, self.embed_dim),
            nn.BatchNorm1d(self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, 2),  # 输出2个类别
            nn.BatchNorm1d(2)
            # nn.Softmax(dim=1)  # 对2个类别应用Softmax，输出为[0, 1]的概率分布
        ).to(self.model.device)

        # self.image_text_matching = nn.Sequential(
        #     nn.Linear(8192, 2 * 4096),
        #     nn.BatchNorm1d(2 * 4096),
        #     nn.Linear(2 * 4096, 4096),
        #     nn.BatchNorm1d(4096),
        #     nn.ReLU(),
        #     nn.Linear(4096, 1),
        #     nn.Sigmoid()
        # ).to(self.model.device)

        self.word_embedding = self.model.model.get_input_embeddings()

    @property
    def device(self):
        return list(self.parameters())[0].device

    def maybe_autocast(self, dtype=torch.bfloat16):
        # if on cpu, don't use autocast
        # if on gpu, use autocast with dtype if provided, otherwise use torch.float16
        enable_autocast = self.device != torch.device("cpu")

        if enable_autocast:
            return torch.cuda.amp.autocast(dtype=dtype)
        else:
            return contextlib.nullcontext()

    def encode_graphs(self, samples):
        graphs = samples['graph']
        graphs = graphs.to(self.model.device)
        n_embeds, _ = self.graph_encoder(graphs.x, graphs.edge_index.long(), graphs.edge_attr)

        # mean pooling
        g_embeds = scatter(n_embeds, graphs.batch, dim=0, reduce='mean')

        return g_embeds

    def forward(self, samples):

        # encode description, questions and labels
        questions = self.tokenizer(samples["question"], add_special_tokens=False)
        descriptions = self.tokenizer(samples["desc"], add_special_tokens=False)
        labels = self.tokenizer(samples["label"], add_special_tokens=False)

        # encode special tokens
        eos_tokens = self.tokenizer(EOS, add_special_tokens=False)
        eos_user_tokens = self.tokenizer(EOS_USER, add_special_tokens=False)
        bos_embeds = self.word_embedding(
            self.tokenizer(BOS, add_special_tokens=False, return_tensors='pt').input_ids[0])
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id)).unsqueeze(0)

        # print('samples',samples)

        # encode graphs
        graph_embeds = self.encode_graphs(samples)
        graph_embeds = self.projector(graph_embeds)

        batch_size = len(samples['id'])
        batch_align_embeds = []
        batch_inputs_embeds = []
        batch_attention_mask = []
        batch_label_input_ids = []
        for i in range(batch_size):
            # Add bos & eos token
            label_input_ids = labels.input_ids[i][:self.max_new_tokens] + eos_tokens.input_ids
            input_ids = descriptions.input_ids[i][:self.max_txt_len] + questions.input_ids[
                i] + eos_user_tokens.input_ids + label_input_ids

            inputs_embeds = self.word_embedding(torch.tensor(input_ids).to(self.model.device))
            inputs_embeds = torch.cat([bos_embeds, graph_embeds[i].unsqueeze(0), inputs_embeds], dim=0)

            descriptions_input_ids = descriptions.input_ids[i][:self.max_txt_len]
            # print(' descriptions.input_ids[i]',descriptions.input_ids[i])
            # print(f"Length of descriptions.input_ids[{i}]:", len(descriptions.input_ids[i]))
            # print(f"Length of descriptions:", len(descriptions_input_ids))

            # wandb.log({
            #     "Length of descriptions.input_ids":len(descriptions.input_ids[i])
            # })

            batch_align_embeds.append(self.word_embedding(torch.tensor(descriptions_input_ids).to(self.model.device)))
            # print('batch_align_embeds:' + str(batch_align_embeds[-1].shape)) # 打印当前添加的张量的形状

            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])
            label_input_ids = [IGNORE_INDEX] * (inputs_embeds.shape[0] - len(label_input_ids)) + label_input_ids
            batch_label_input_ids.append(label_input_ids)

        # pad inputs_embeds
        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]
            batch_label_input_ids[i] = [IGNORE_INDEX] * pad_length + batch_label_input_ids[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask).to(self.model.device)
        label_input_ids = torch.tensor(batch_label_input_ids).to(self.model.device)

        torch.cuda.empty_cache()

        with self.maybe_autocast():
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=label_input_ids,
            )
        # print('batch_align_embeds', batch_align_embeds)
        # 对 batch_align_embeds 进行池化，生成平均值
        pooled_align_embeds = [align.mean(dim=0, keepdim=True) for align in batch_align_embeds]
        pooled_align_embeds = torch.cat(pooled_align_embeds, dim=0)

        # 扩展 pooled_align_embeds 和 graph_embeds 的维度，形状分别为 [batch_size, 1, embed_dim] 和 [1, batch_size, embed_dim]
        pooled_align_embeds_expanded = pooled_align_embeds.unsqueeze(1)  # [batch_size, 1, embed_dim]
        graph_embeds_expanded = graph_embeds.unsqueeze(0)  # [1, batch_size, embed_dim]

        # 通过广播机制拼接特征，得到形状 [batch_size, batch_size, 2 * embed_dim]
        combined = torch.cat([pooled_align_embeds_expanded.expand(-1, batch_size, -1),
                              graph_embeds_expanded.expand(batch_size, -1, -1)], dim=-1)
        # print('combined1', combined)
        # 调整形状以适配分类网络输入，形状 [batch_size * batch_size, 2 * embed_dim]
        combined = combined.view(-1, 2 * self.embed_dim)

        # print('combined2',combined)
        # 分类网络计算相似性，输出形状 [batch_size * batch_size, 1]
        similarities = self.image_text_matching(combined)

        # 创建对角矩阵
        identity_matrix = torch.eye(batch_size)

        # 转换为一维张量
        flattened_matrix = identity_matrix.flatten()

        # 找到值为 0 和 1 的索引
        zero_indices = torch.where(flattened_matrix == 0)[0]
        one_indices = torch.where(flattened_matrix == 1)[0]

        # est Acc 0.889891696750
        # 随机选择 16 个 0 的索引
        # 获取所有 0 的索引
        # 检查并采样
        zero_indices_list = zero_indices.tolist()
        if len(zero_indices_list) < 16:
            random_zero_indices = random.sample(zero_indices_list, len(zero_indices_list))  # 抽取全部元素
        else:
            random_zero_indices = random.sample(zero_indices_list, 16)  # 正常抽取 16 个

            # 拼接 1 的索引和随机选择的 0 的索引
        combined_indices = one_indices.tolist() + random_zero_indices

        random.shuffle(combined_indices)

        # 从 similarities 中选择这些索引的元素
        selected_similarities = similarities[combined_indices]

        # print('selected_similarities2', selected_similarities)
        selected_flattened_matrix = flattened_matrix[combined_indices]

        # 转换 selected_flattened_matrix 为整数类型
        target = selected_flattened_matrix.long()  # CrossEntropyLoss 需要整数标签
        # logits = torch.cat([1 - selected_similarities, selected_similarities], dim=1)  # [N, 2]

        # 定义 CrossEntropyLoss
        criterion = nn.CrossEntropyLoss()
        # 计算损失
        itm_loss = criterion(selected_similarities, target.to(self.model.device))
        # print('logits',logits)
        # print('logits',logits.shape)
        # print('target',target)
        # print('target',target.shape)
        #
        wandb.log({
            "Cross-Entropy Loss": itm_loss.item(),
            "outputs.loss": outputs.loss.item()
        })
        #
        # print("Cross-Entropy Loss", itm_loss.item())
        # print("outputs.loss",outputs.loss.item())

        return 2 * outputs.loss + itm_loss

    def inference(self, samples):

        # encode description and questions
        questions = self.tokenizer(samples["question"], add_special_tokens=False)
        descriptions = self.tokenizer(samples["desc"], add_special_tokens=False)

        # encode special tokens
        eos_user_tokens = self.tokenizer(EOS_USER, add_special_tokens=False)
        bos_embeds = self.word_embedding(
            self.tokenizer(BOS, add_special_tokens=False, return_tensors='pt').input_ids[0])
        pad_embeds = self.word_embedding(torch.tensor(self.tokenizer.pad_token_id)).unsqueeze(0)

        # encode graphs
        graph_embeds = self.encode_graphs(samples)
        graph_embeds = self.projector(graph_embeds)

        batch_size = len(samples['id'])
        batch_inputs_embeds = []
        batch_attention_mask = []
        for i in range(batch_size):
            # Add bos & eos token
            input_ids = descriptions.input_ids[i][:self.max_txt_len] + questions.input_ids[
                i] + eos_user_tokens.input_ids
            inputs_embeds = self.word_embedding(torch.tensor(input_ids).to(self.model.device))
            inputs_embeds = torch.cat([bos_embeds, graph_embeds[i].unsqueeze(0), inputs_embeds], dim=0)
            batch_inputs_embeds.append(inputs_embeds)
            batch_attention_mask.append([1] * inputs_embeds.shape[0])

        # pad inputs_embeds
        max_length = max([x.shape[0] for x in batch_inputs_embeds])
        for i in range(batch_size):
            pad_length = max_length - batch_inputs_embeds[i].shape[0]
            batch_inputs_embeds[i] = torch.cat([pad_embeds.repeat(pad_length, 1), batch_inputs_embeds[i]])
            batch_attention_mask[i] = [0] * pad_length + batch_attention_mask[i]

        inputs_embeds = torch.stack(batch_inputs_embeds, dim=0).to(self.model.device)
        attention_mask = torch.tensor(batch_attention_mask).to(self.model.device)

        with self.maybe_autocast():
            outputs = self.model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=self.max_new_tokens,
                attention_mask=attention_mask,
                # do_sample=True,
                use_cache=True  # IMPORTANT!
            )
        pred = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        return {'id': samples['id'],
                'pred': pred,
                'label': samples['label'],
                'question': samples['question'],
                'desc': samples['desc'], }

    def print_trainable_params(self):
        trainable_params = 0
        all_param = 0

        for _, param in self.named_parameters():
            num_params = param.numel()

            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params

        return trainable_params, all_param
