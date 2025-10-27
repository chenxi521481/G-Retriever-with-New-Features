import torch
import numpy as np
from pcst_fast import pcst_fast
from torch_geometric.data.data import Data


def retrieval_via_pcst(graph, q_emb, textual_nodes, textual_edges, topk=3, topk_e=3, cost_e=0.5):
    c = 0.01
    if len(textual_nodes) == 0 or len(textual_edges) == 0:
        desc = textual_nodes.to_csv(index=False) + '\n' + textual_edges.to_csv(index=False, columns=['src', 'edge_attr', 'dst'])
        graph = Data(x=graph.x, edge_index=graph.edge_index, edge_attr=graph.edge_attr, num_nodes=graph.num_nodes)
        return graph, desc

    root = -1  # unrooted
    num_clusters = 1
    pruning = 'gw'
    verbosity_level = 0

    if topk > 0:
        n_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, graph.x)
        topk = min(topk, graph.num_nodes)
        _, topk_n_indices = torch.topk(n_prizes, topk, largest=True)

        n_prizes = torch.zeros_like(n_prizes)
        n_prizes[topk_n_indices] = torch.arange(topk, 0, -1).float()
    else:
        n_prizes = torch.zeros(graph.num_nodes)

    if topk_e > 0:
        e_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, graph.edge_attr)
        topk_e = min(topk_e, e_prizes.unique().size(0))

        topk_e_values, _ = torch.topk(e_prizes.unique(), topk_e, largest=True)
        e_prizes[e_prizes < topk_e_values[-1]] = 0.0
        last_topk_e_value = topk_e
        for k in range(topk_e):
            indices = e_prizes == topk_e_values[k]
            value = min((topk_e-k)/sum(indices), last_topk_e_value)
            e_prizes[indices] = value
            last_topk_e_value = value*(1-c)
        # reduce the cost of the edges such that at least one edge is selected
        cost_e = min(cost_e, e_prizes.max().item()*(1-c/2))
    else:
        e_prizes = torch.zeros(graph.num_edges)

    costs = []
    edges = []
    vritual_n_prizes = []
    virtual_edges = []
    virtual_costs = []
    mapping_n = {}
    mapping_e = {}
    for i, (src, dst) in enumerate(graph.edge_index.T.numpy()):
        prize_e = e_prizes[i]
        if prize_e <= cost_e:
            mapping_e[len(edges)] = i
            edges.append((src, dst))
            costs.append(cost_e - prize_e)
        else:
            virtual_node_id = graph.num_nodes + len(vritual_n_prizes)
            mapping_n[virtual_node_id] = i
            virtual_edges.append((src, virtual_node_id))
            virtual_edges.append((virtual_node_id, dst))
            virtual_costs.append(0)
            virtual_costs.append(0)
            vritual_n_prizes.append(prize_e - cost_e)

    prizes = np.concatenate([n_prizes, np.array(vritual_n_prizes)])
    num_edges = len(edges)
    if len(virtual_costs) > 0:
        costs = np.array(costs+virtual_costs)
        edges = np.array(edges+virtual_edges)

    vertices, edges = pcst_fast(edges, prizes, costs, root, num_clusters, pruning, verbosity_level)

    selected_nodes = vertices[vertices < graph.num_nodes]
    selected_edges = [mapping_e[e] for e in edges if e < num_edges]
    virtual_vertices = vertices[vertices >= graph.num_nodes]
    if len(virtual_vertices) > 0:
        virtual_vertices = vertices[vertices >= graph.num_nodes]
        virtual_edges = [mapping_n[i] for i in virtual_vertices]
        selected_edges = np.array(selected_edges+virtual_edges)

    edge_index = graph.edge_index[:, selected_edges]
    selected_nodes = np.unique(np.concatenate([selected_nodes, edge_index[0].numpy(), edge_index[1].numpy()]))

    n = textual_nodes.iloc[selected_nodes]
    e = textual_edges.iloc[selected_edges]
    desc = n.to_csv(index=False)+'\n'+e.to_csv(index=False, columns=['src', 'edge_attr', 'dst'])

    mapping = {n: i for i, n in enumerate(selected_nodes.tolist())}

    x = graph.x[selected_nodes]
    edge_attr = graph.edge_attr[selected_edges]
    src = [mapping[i] for i in edge_index[0].tolist()]
    dst = [mapping[i] for i in edge_index[1].tolist()]
    edge_index = torch.LongTensor([src, dst])
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=len(selected_nodes))

    return data, desc


def retrieval_via_gaee_pcst_2(gaee_graph, gaee_q_emb, graph, q_emb, textual_nodes, textual_edges, gaee_topk=3,  topk=3, topk_e=3, cost_e=0.5):
    c = 0.01
    if len(textual_nodes) == 0 or len(textual_edges) == 0:
        desc = textual_nodes.to_csv(index=False) + '\n' + textual_edges.to_csv(index=False, columns=['src', 'edge_attr', 'dst'])
        graph = Data(x=graph.x, edge_index=graph.edge_index, edge_attr=graph.edge_attr, num_nodes=graph.num_nodes)
        return graph, desc

    root = -1  # unrooted
    num_clusters = 1
    pruning = 'gw'
    verbosity_level = 0

    # print('gaee_graph:',gaee_graph)
    # print('gaee_graph,shape:', gaee_graph.shape)
    # print('gaee_q_emb[0]:',gaee_q_emb[0])
    # print('gaee_q_emb[0].shape:',gaee_q_emb[0].shape)
    #
    # print('graph:',graph)
    # print('graph.x:',graph.x)
    # print('graph.x.shape:',graph.x.shape)
    # print('q_emb:', q_emb)
    # print('q_emb.shape:', q_emb.shape)

    print(' graph.num_nodes', graph.num_nodes)

    if topk > 0:
        n_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, graph.x)
        topk = min(topk, graph.num_nodes)
        _, topk_n_indices = torch.topk(n_prizes, topk, largest=True)
        # print('topk_n_indices:',topk_n_indices)
        n_prizes = torch.zeros_like(n_prizes)
        n_prizes[topk_n_indices] = torch.arange(topk, 0, -1).float()
    else:
        n_prizes = torch.zeros(graph.num_nodes)

    print('n_prizes', n_prizes)

    if gaee_topk > 0:
        gaee_n_prizes = torch.nn.CosineSimilarity(dim=-1)(gaee_q_emb[0], gaee_graph)
        gaee_topk = min(gaee_topk, len(gaee_graph))
        _, topk_gaee_n_indices = torch.topk(gaee_n_prizes, gaee_topk, largest=True)

        # print('topk_gaee_n_indices:',topk_gaee_n_indices)

        gaee_n_prizes = torch.zeros_like(gaee_n_prizes)
        gaee_n_prizes[topk_gaee_n_indices] = torch.arange(gaee_topk, 0, -1).float()
    else:
        gaee_n_prizes = torch.zeros(len(gaee_graph))

    n_prizes

    if topk_e > 0:
        e_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, graph.edge_attr)
        print('e_prizes', e_prizes)
        topk_e = min(topk_e, e_prizes.unique().size(0))

        topk_e_values, _ = torch.topk(e_prizes.unique(), topk_e, largest=True)
        print('topk_e_values', topk_e_values)
        e_prizes[e_prizes < topk_e_values[-1]] = 0.0
        last_topk_e_value = topk_e
        for k in range(topk_e):
            indices = e_prizes == topk_e_values[k]
            value = min((topk_e-k)/sum(indices), last_topk_e_value)
            e_prizes[indices] = value
            last_topk_e_value = value*(1-c)
        # reduce the cost of the edges such that at least one edge is selected
        cost_e = min(cost_e, e_prizes.max().item()*(1-c/2))
    else:
        e_prizes = torch.zeros(graph.num_edges)

    costs = []
    edges = []
    vritual_n_prizes = []
    virtual_edges = []
    virtual_costs = []
    mapping_n = {}
    mapping_e = {}
    for i, (src, dst) in enumerate(graph.edge_index.T.numpy()):
        prize_e = e_prizes[i]
        if prize_e <= cost_e:
            mapping_e[len(edges)] = i
            edges.append((src, dst))
            costs.append(cost_e - prize_e)
        else:
            virtual_node_id = graph.num_nodes + len(vritual_n_prizes)
            mapping_n[virtual_node_id] = i
            virtual_edges.append((src, virtual_node_id))
            virtual_edges.append((virtual_node_id, dst))
            virtual_costs.append(0)
            virtual_costs.append(0)
            vritual_n_prizes.append(prize_e - cost_e)

    print('vritual_n_prizes',vritual_n_prizes)
    print('virtual_edges', virtual_edges)
    print('virtual_costs', virtual_costs)
    print('mapping_n', mapping_n)
    # print('mapping_e', mapping_e)

    prizes_old = np.concatenate([n_prizes,np.array(vritual_n_prizes)])
    print('prizes_old:',prizes_old)
    print('prizes_old.shape:',prizes_old.shape)

    prizes = np.concatenate([n_prizes, gaee_n_prizes,np.array(vritual_n_prizes)])
    print('prizes:',prizes)
    print('prizes.shape:',prizes.shape)

    num_edges = len(edges)

    if len(virtual_costs) > 0:
        costs = np.array(costs+virtual_costs)
        edges = np.array(edges+virtual_edges)

    # vertices_old, edges_old = pcst_fast(edges, prizes_old, costs, root, num_clusters, pruning, verbosity_level)
    # print('vertices_old:',vertices_old)
    # print('vertices_old.shape:',vertices_old.shape)
    #
    # print('edges_old:',edges_old)
    # print('edges_old.shape:',edges_old.shape)

    print('costs:',costs)
    print('costs.shape:',costs.shape)
    print('edges:',edges)
    print('edges.shape:',edges.shape)
    print('num_edges:',num_edges)
    vertices, edges = pcst_fast(edges, prizes, costs, root, num_clusters, pruning, verbosity_level)
    print('vertices:',vertices)
    print('vertices.shape:',vertices.shape)
    print('edges:',edges)
    print('edges.shape:',edges.shape)
    selected_nodes = vertices[vertices < graph.num_nodes]
    # print('graph.num_nodes',graph.num_nodes)
    selected_edges = [mapping_e[e] for e in edges if e < num_edges]
    # print('selected_nodes:',selected_nodes)
    # print('selected_edges:',selected_edges)
    virtual_vertices = vertices[vertices >= graph.num_nodes]
    print('virtual_vertices:',virtual_vertices)
    print('mapping_n',mapping_n)
    if len(virtual_vertices) > 0:
        virtual_vertices = vertices[vertices >= graph.num_nodes]
        virtual_edges = [mapping_n[i] for i in virtual_vertices]
        selected_edges = np.array(selected_edges+virtual_edges)

    edge_index = graph.edge_index[:, selected_edges]
    # print('selected_nodes:',selected_nodes)
    # print('edge_index',edge_index)
    selected_nodes = np.unique(np.concatenate([selected_nodes, edge_index[0].numpy(), edge_index[1].numpy()]))
    # print('selected_nodes:',selected_nodes)

    n = textual_nodes.iloc[selected_nodes]
    # print('n',n)
    e = textual_edges.iloc[selected_edges]
    # print('e',e)
    desc = n.to_csv(index=False)+'\n'+e.to_csv(index=False, columns=['src', 'edge_attr', 'dst'])
    # print('desc:',desc)
    mapping = {n: i for i, n in enumerate(selected_nodes.tolist())}
    # print('mapping:', mapping)

    x = graph.x[selected_nodes]
    edge_attr = graph.edge_attr[selected_edges]
    # print('edge_attr',edge_attr)
    src = [mapping[i] for i in edge_index[0].tolist()]
    dst = [mapping[i] for i in edge_index[1].tolist()]
    edge_index = torch.LongTensor([src, dst])
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=len(selected_nodes))

    return data, desc


def retrieval_via_gaee_pcst(gaee_graph, gaee_q_emb, graph, q_emb, textual_nodes, textual_edges, gaee_topk=3, topk=3,topk_e=3, cost_e=0.5):
    c = 0.01
    if len(textual_nodes) == 0 or len(textual_edges) == 0:
        desc = textual_nodes.to_csv(index=False) + '\n' + textual_edges.to_csv(index=False, columns=['src', 'edge_attr', 'dst'])
        graph = Data(x=graph.x, edge_index=graph.edge_index, edge_attr=graph.edge_attr, num_nodes=graph.num_nodes)
        return graph, desc

    root = -1  # unrooted
    num_clusters = 1
    pruning = 'gw'
    verbosity_level = 0


    if gaee_topk > 0:
        gaee_n_prizes = torch.nn.CosineSimilarity(dim=-1)(gaee_q_emb[0], gaee_graph)
        gaee_topk = min(gaee_topk, len(gaee_graph))
        _, topk_gaee_n_indices = torch.topk(gaee_n_prizes, gaee_topk, largest=True)

        # print('topk_gaee_n_indices:',topk_gaee_n_indices)

        gaee_n_prizes = torch.zeros_like(gaee_n_prizes)
        gaee_n_prizes[topk_gaee_n_indices] = torch.arange(gaee_topk, 0, -1).float()
    else:
        gaee_n_prizes = torch.zeros(len(gaee_graph))
    if topk > 0:
        n_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, graph.x)
        topk = min(topk, graph.num_nodes)
        _, topk_n_indices = torch.topk(n_prizes, topk, largest=True)

        n_prizes = torch.zeros_like(n_prizes)
        n_prizes[topk_n_indices] = torch.arange(topk, 0, -1).float()
    else:
        n_prizes = torch.zeros(graph.num_nodes)

    if topk_e > 0:
        e_prizes = torch.nn.CosineSimilarity(dim=-1)(q_emb, graph.edge_attr)
        topk_e = min(topk_e, e_prizes.unique().size(0))

        topk_e_values, _ = torch.topk(e_prizes.unique(), topk_e, largest=True)
        e_prizes[e_prizes < topk_e_values[-1]] = 0.0
        last_topk_e_value = topk_e
        for k in range(topk_e):
            indices = e_prizes == topk_e_values[k]
            value = min((topk_e-k)/sum(indices), last_topk_e_value)
            e_prizes[indices] = value
            last_topk_e_value = value*(1-c)
        # reduce the cost of the edges such that at least one edge is selected
        cost_e = min(cost_e, e_prizes.max().item()*(1-c/2))
    else:
        e_prizes = torch.zeros(graph.num_edges)


    costs = []
    edges = []
    vritual_n_prizes = []
    virtual_edges = []
    virtual_costs = []
    mapping_n = {}
    mapping_e = {}
    for i, (src, dst) in enumerate(graph.edge_index.T.numpy()):
        prize_e = e_prizes[i]
        if prize_e <= cost_e:
            mapping_e[len(edges)] = i
            edges.append((src, dst))
            costs.append(cost_e - prize_e)
        else:
            virtual_node_id = graph.num_nodes + len(vritual_n_prizes)
            mapping_n[virtual_node_id] = i
            virtual_edges.append((src, virtual_node_id))
            virtual_edges.append((virtual_node_id, dst))
            virtual_costs.append(0)
            virtual_costs.append(0)
            vritual_n_prizes.append(prize_e - cost_e)

    num_edges = len(edges)
    if len(virtual_costs) > 0:
        costs = np.array(costs+virtual_costs)
        edges = np.array(edges+virtual_edges)

    #无gaae的
    prizes = np.concatenate([n_prizes, np.array(vritual_n_prizes)])
    vertices_org, edges_org = pcst_fast(edges, prizes, costs, root, num_clusters, pruning, verbosity_level)

    selected_nodes_org = vertices_org[vertices_org < graph.num_nodes]
    selected_edges_org = [mapping_e[e] for e in edges_org if e < num_edges]
    virtual_vertices_org = vertices_org[vertices_org >= graph.num_nodes]
    if len(virtual_vertices_org) > 0:
        virtual_vertices_org = vertices_org[vertices_org >= graph.num_nodes]
        virtual_edges_org = [mapping_n[i] for i in virtual_vertices_org]
        selected_edges_org = np.array(selected_edges_org+virtual_edges_org)

    #有gaae的
    prizes_gaae = np.concatenate([gaee_n_prizes, np.array(vritual_n_prizes)])
    vertices_gaae, edges_gaae = pcst_fast(edges, prizes_gaae, costs, root, num_clusters, pruning, verbosity_level)

    selected_nodes_gaae = vertices_gaae[vertices_gaae < graph.num_nodes]
    selected_edges_gaae = [mapping_e[e] for e in edges_gaae if e < num_edges]
    virtual_vertices_gaae = vertices_gaae[vertices_gaae >= graph.num_nodes]
    if len(virtual_vertices_gaae) > 0:
        virtual_vertices_gaae = vertices_gaae[vertices_gaae >= graph.num_nodes]
        virtual_edges_gaae = [mapping_n[i] for i in virtual_vertices_gaae]
        selected_edges_gaae = np.array(selected_edges_gaae+virtual_edges_gaae)

    # print('selected_nodes_org',selected_nodes_org)
    # print('selected_edges_org',selected_edges_org)
    # print('selected_nodes_gaae',selected_nodes_gaae)
    # print('selected_edges_gaae',selected_edges_gaae)
    # 合并两个数组并去重
    selected_nodes = np.unique(np.concatenate((selected_nodes_org, selected_nodes_gaae)))
    selected_edges = np.unique(np.concatenate((selected_edges_org, selected_edges_gaae)))

    # print(selected_edges)

    edge_index = graph.edge_index[:, selected_edges]
    # print('edge_index',edge_index)

    selected_nodes = np.unique(np.concatenate([selected_nodes, edge_index[0].numpy(), edge_index[1].numpy()]))

    n = textual_nodes.iloc[selected_nodes]
    e = textual_edges.iloc[selected_edges]
    desc = n.to_csv(index=False)+'\n'+e.to_csv(index=False, columns=['src', 'edge_attr', 'dst'])

    mapping = {n: i for i, n in enumerate(selected_nodes.tolist())}
    # print('mapping',mapping)

    x = graph.x[selected_nodes]
    edge_attr = graph.edge_attr[selected_edges]
    # print('edge_attr',edge_attr)
    src = [mapping[i] for i in edge_index[0].tolist()]
    dst = [mapping[i] for i in edge_index[1].tolist()]
    edge_index = torch.LongTensor([src, dst])
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=len(selected_nodes))

    return data, desc
