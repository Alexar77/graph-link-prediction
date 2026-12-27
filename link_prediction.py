# IMPORTS AND SETUP
import math
import os
import random
import sys

# Cross-platform UTF-8 console output support
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.data import CoraGraphDataset
from dgl.nn import GraphConv
from node2vec import Node2Vec
from sklearn.metrics import average_precision_score, roc_auc_score


TEST_RATIO = 0.10
SEED = 67


# 1.1 ΔΙΑΧΩΡΙΣΜΟΣ ΔΕΔΟΜΕΝΩΝ

def load_cora():
    dataset = CoraGraphDataset()
    dgl_graph = dataset[0]

    source, target = dgl_graph.edges()
    graph = nx.Graph()
    graph.add_nodes_from(range(dgl_graph.num_nodes()))

    for u, v in zip(source.tolist(), target.tolist()):
        if u != v: #remove self-loops
            graph.add_edge(u, v)

    largest_component = max(nx.connected_components(graph), key=len)
    graph = graph.subgraph(largest_component).copy() #remove everything except LCC

    old_nodes = sorted(graph.nodes())
    mapping = {old_id: new_id for new_id, old_id in enumerate(old_nodes)}
    graph = nx.relabel_nodes(graph, mapping)
    node_features = dgl_graph.ndata["feat"][old_nodes]

    return graph, node_features


def split_edges(full_graph, test_ratio=TEST_RATIO, seed=SEED):
    edges = list(full_graph.edges())
    test_size = int(len(edges) * test_ratio)

    random_generator = random.Random(seed)
    random_generator.shuffle(edges)

    train_graph = full_graph.copy()
    test_edges = []

    # Μια ακμή μπαίνει στο test set μόνο αν η αφαίρεσή της
    # δεν αποσυνδέει το training graph.
    for edge in edges:
        if len(test_edges) == test_size:
            break

        train_graph.remove_edge(*edge)
        if nx.is_connected(train_graph):
            test_edges.append(edge)
        else:
            train_graph.add_edge(*edge)

    if len(test_edges) != test_size:
        raise RuntimeError("Δεν δημιουργήθηκε test set με το ζητούμενο μέγεθος")

    train_edges = list(train_graph.edges())

    assert nx.is_connected(train_graph)
    assert set(train_edges).isdisjoint(test_edges)
    assert len(train_edges) + len(test_edges) == full_graph.number_of_edges()

    return train_graph, train_edges, test_edges


# 1.2 ΑΡΝΗΤΙΚΗ ΔΕΙΓΜΑΤΟΛΗΨΙΑ

def _sample_non_edges(num_nodes, num_samples, exclude_edges, rng):
    """Uniformly sample random non-edges (u, v) with u < v."""
    neg_edges = set()
    total_possible = num_nodes * (num_nodes - 1) // 2
    if len(exclude_edges) + num_samples > total_possible:
        raise ValueError("Requested more negative samples than available non-edges.")

    while len(neg_edges) < num_samples:
        u = rng.randint(0, num_nodes - 1)
        v = rng.randint(0, num_nodes - 1)
        if u == v:
            continue
        edge = (u, v) if u < v else (v, u)
        if edge not in exclude_edges and edge not in neg_edges:
            neg_edges.add(edge)

    return list(neg_edges)


def sample_negative_edges(full_graph, train_edges, test_edges, seed=SEED):
    """
    Sample disjoint negative edge sets for both train and test sets.
    """
    num_nodes = full_graph.number_of_nodes()
    full_edges_set = {tuple(sorted(e)) for e in full_graph.edges()}

    # Negative samples for the test set
    test_neg_edges = _sample_non_edges(
        num_nodes=num_nodes,
        num_samples=len(test_edges),
        exclude_edges=full_edges_set,
        rng=random.Random(seed),
    )

    # Negative samples for the training set
    train_neg_edges = _sample_non_edges(
        num_nodes=num_nodes,
        num_samples=len(train_edges),
        exclude_edges=full_edges_set | set(test_neg_edges),
        rng=random.Random(seed + 1),
    )

    # Sanity checks
    assert len(test_neg_edges) == len(test_edges)
    assert len(train_neg_edges) == len(train_edges)
    assert full_edges_set.isdisjoint(test_neg_edges)
    assert full_edges_set.isdisjoint(train_neg_edges)
    assert set(test_neg_edges).isdisjoint(train_neg_edges)

    return train_neg_edges, test_neg_edges


# 1.3 ΜΕΤΡΙΚΕΣ ΑΞΙΟΛΟΓΗΣΗΣ

def evaluate_metrics(positive_scores, negative_scores):
    """Calculate ROC-AUC and AUPRC from positive and negative predictions."""
    if len(positive_scores) == 0 or len(negative_scores) == 0:
        raise ValueError("Both positive and negative scores are required.")

    labels = [1] * len(positive_scores) + [0] * len(negative_scores)
    scores = list(positive_scores) + list(negative_scores)

    return {
        "auc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
    }


# 2. ΜΕΡΟΣ Α: ΕΥΡΙΣΤΙΚΕΣ ΜΕΘΟΔΟΙ

def common_neighbors_score(graph, u, v):
    """Return the number of common neighbors of u and v."""
    neighbors_u = set(graph.neighbors(u))
    neighbors_v = set(graph.neighbors(v))
    return len(neighbors_u & neighbors_v)


def jaccard_score(graph, u, v):
    """Return the Jaccard similarity of the neighborhoods of u and v."""
    neighbors_u = set(graph.neighbors(u))
    neighbors_v = set(graph.neighbors(v))
    union = neighbors_u | neighbors_v

    if not union:
        return 0.0

    return len(neighbors_u & neighbors_v) / len(union)


def adamic_adar_score(graph, u, v):
    """Return the Adamic-Adar score for u and v."""
    common_neighbors = set(graph.neighbors(u)) & set(graph.neighbors(v))

    return sum(
        1 / math.log(graph.degree(neighbor))
        for neighbor in common_neighbors
        if graph.degree(neighbor) > 1
    )


def resource_allocation_score(graph, u, v):
    """Return the Resource Allocation score for u and v."""
    common_neighbors = set(graph.neighbors(u)) & set(graph.neighbors(v))

    return sum(
        1 / graph.degree(neighbor)
        for neighbor in common_neighbors
        if graph.degree(neighbor) > 0
    )


def rooted_page_rank_score(graph, u, v, alpha=0.79):
    """Return the personalized PageRank of v when u is the root node."""
    cache = graph.graph.setdefault("_rooted_page_rank_scores", {})
    cache_key = (u, alpha)
    if cache_key not in cache:
        personalization = {node: 0.0 for node in graph.nodes()}
        personalization[u] = 1.0
        cache[cache_key] = nx.pagerank(
            graph,
            alpha=alpha,
            personalization=personalization,
        )

    return cache[cache_key][v]


def symmetric_rooted_page_rank_score(graph, u, v, alpha=0.90):
    """Average the two rooted PageRank scores for an undirected pair."""
    score_from_u = rooted_page_rank_score(graph, u, v, alpha=alpha)
    score_from_v = rooted_page_rank_score(graph, v, u, alpha=alpha)
    return (score_from_u + score_from_v) / 2


def evaluate_heuristic(graph, positive_edges, negative_edges, heuristic):
    """Evaluate one heuristic on the same positive and negative test pairs."""
    positive_scores = [heuristic(graph, u, v) for u, v in positive_edges]
    negative_scores = [heuristic(graph, u, v) for u, v in negative_edges]

    return evaluate_metrics(positive_scores, negative_scores)


# 3.1 ΕΚΜΑΘΗΣΗ ΕΝΣΩΜΑΤΩΣΕΩΝ

def learn_node_embeddings(
    graph,
    dimensions=64,
    walk_length=40,
    num_walks=10,
    window=5,
    epochs=5,
    p=1.0,
    q=1.0,
    seed=SEED,
):
    """Learn one Node2Vec embedding for every node in a graph."""
    expected_nodes = set(range(graph.number_of_nodes()))
    if set(graph.nodes()) != expected_nodes:
        raise ValueError("Graph node IDs must be consecutive and start at zero.")

    node2vec = Node2Vec(
        graph,
        dimensions=dimensions,
        walk_length=walk_length,
        num_walks=num_walks,
        p=p,
        q=q,
        workers=1,
        quiet=True,
        seed=seed,
    )
    word2vec = node2vec.fit(
        window=window,
        min_count=0,
        batch_words=128,
        epochs=epochs,
        seed=seed,
    )

    embeddings = torch.empty(
        (graph.number_of_nodes(), dimensions),
        dtype=torch.float32,
    )
    for node in graph.nodes():
        embeddings[node] = torch.tensor(
            word2vec.wv[str(node)],
            dtype=torch.float32,
        )

    # Normalize each node vector to the same length before building edges.
    return torch.nn.functional.normalize(embeddings, p=2, dim=1)


# 3.2 ΠΡΟΒΛΕΨΗ ΣΥΝΔΕΣΜΩΝ ΜΕ MLP

def create_edge_embeddings(node_embeddings, edges):
    """Create an edge embedding from Hadamard product and sum."""
    if not edges:
        return torch.empty(
            (0, 2 * node_embeddings.shape[1]),
            dtype=node_embeddings.dtype,
        )

    edge_indices = torch.tensor(edges, dtype=torch.long)
    source_embeddings = node_embeddings[edge_indices[:, 0]]
    target_embeddings = node_embeddings[edge_indices[:, 1]]
    hadamard = source_embeddings * target_embeddings
    return torch.cat(
        [hadamard, source_embeddings + target_embeddings],
        dim=1,
    )


class EdgeMLP(torch.nn.Module):
    """A small MLP that classifies an edge embedding."""

    def __init__(self, input_dim, hidden_dim=32):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, edge_embeddings):
        return self.layers(edge_embeddings)


def train_edge_mlp(
    node_embeddings,
    train_edges,
    train_neg_edges,
    hidden_dim=32,
    epochs=100,
    learning_rate=0.01,
    seed=SEED,
):
    """Train an MLP using positive and negative training edge examples."""
    torch.manual_seed(seed)

    positive_edge_embeddings = create_edge_embeddings(
        node_embeddings, train_edges
    )
    negative_edge_embeddings = create_edge_embeddings(
        node_embeddings, train_neg_edges
    )
    edge_embeddings = torch.cat(
        [positive_edge_embeddings, negative_edge_embeddings]
    )
    labels = torch.cat(
        [
            torch.ones(len(positive_edge_embeddings), 1),
            torch.zeros(len(negative_edge_embeddings), 1),
        ]
    )

    model = EdgeMLP(edge_embeddings.shape[1], hidden_dim=hidden_dim)
    loss_function = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(edge_embeddings)
        loss = loss_function(logits, labels)
        loss.backward()
        optimizer.step()

    return model, float(loss.item())


def predict_edge_scores(
    model,
    node_embeddings,
    edges,
):
    """Return probabilities that the supplied edges exist."""
    edge_embeddings = create_edge_embeddings(node_embeddings, edges)

    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(edge_embeddings)).squeeze(1).tolist()


def evaluate_embedding_mlp(
    node_embeddings,
    train_edges,
    train_neg_edges,
    test_edges,
    test_neg_edges,
    hidden_dim=256,
    epochs=200,
    learning_rate=0.001,
):
    """Train and evaluate the same MLP for one set of node embeddings."""
    model, final_loss = train_edge_mlp(
        node_embeddings,
        train_edges,
        train_neg_edges,
        hidden_dim=hidden_dim,
        epochs=epochs,
        learning_rate=learning_rate,
    )
    positive_scores = predict_edge_scores(
        model, node_embeddings, test_edges
    )
    negative_scores = predict_edge_scores(
        model, node_embeddings, test_neg_edges
    )

    return final_loss, evaluate_metrics(positive_scores, negative_scores)


# 4.1 ΜΕΡΟΣ Γ: GCN ENCODER

def build_dgl_graph(nx_graph):
    """
    Convert an undirected NetworkX graph to a bidirectional DGLGraph with self-loops.
    """
    src, dst = [], []
    for u, v in nx_graph.edges():
        src.extend([u, v])
        dst.extend([v, u])

    g = dgl.graph(
        (torch.tensor(src, dtype=torch.int64), torch.tensor(dst, dtype=torch.int64)),
        num_nodes=nx_graph.number_of_nodes(),
    )
    # Kipf & Welling (2016): A_tilde = A + I_N (self-loops)
    return dgl.add_self_loop(g)


class GCNEncoder(nn.Module):
    """
    GCN Encoder based on Kipf & Welling (2016).
    Applies symmetric normalized graph convolutions across num_layers.
    """

    def __init__(self, in_feats, hidden_feats=64, out_feats=32, num_layers=1, dropout=0.1):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        self.layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        self.num_layers = num_layers

        if num_layers == 1:
            self.layers.append(GraphConv(in_feats, out_feats))
        else:
            self.layers.append(GraphConv(in_feats, hidden_feats))
            for _ in range(num_layers - 2):
                self.layers.append(GraphConv(hidden_feats, hidden_feats))
            self.layers.append(GraphConv(hidden_feats, out_feats))

    def forward(self, g, feats):
        h = feats
        for i, layer in enumerate(self.layers):
            h = layer(g, h)
            if i != self.num_layers - 1:
                h = F.relu(h)
                h = self.dropout(h)
        return h


# 4.2 ΜΕΡΟΣ Γ: GNN PREDICTOR

class DotPredictor(nn.Module):
    """
    Non-parametric Dot Product Link Predictor: score(u, v) = z_u^T * z_v.
    Based on Kipf & Welling (2016) Graph Auto-Encoders (GAE).
    Zero-parameter decoder avoiding overfitting on Cora.
    """

    def forward(self, z, src, dst):
        # Compute raw logits for edge pairs (src[i], dst[i]).
        if not isinstance(src, torch.Tensor):
            src = torch.tensor(src, dtype=torch.int64, device=z.device)
        if not isinstance(dst, torch.Tensor):
            dst = torch.tensor(dst, dtype=torch.int64, device=z.device)

        return (z[src] * z[dst]).sum(dim=-1)

    def predict(self, z, src, dst):
        # Compute edge probabilities in [0, 1] using sigmoid.
        return torch.sigmoid(self.forward(z, src, dst))


# 4.3 ΜΕΡΟΣ Γ: ΠΡΟΠΟΝΗΣΗ & ΑΞΙΟΛΟΓΗΣΗ GNN

def train_gnn_link_predictor(
    gcn_encoder,
    dot_predictor,
    dgl_graph,
    node_features,
    train_edges,
    full_graph,
    test_neg_edges,
    epochs=300,
    lr=0.02,
    weight_decay=0.0,
    seed=SEED,
    log_interval=50,
):
    """
    Train GCN Encoder and Link Predictor end-to-end using BCEWithLogitsLoss
    with dynamic negative sampling per epoch.
    """
    optimizer = torch.optim.Adam(
        list(gcn_encoder.parameters()) + list(dot_predictor.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()

    # Train across undirected positive training edges (DotPredictor is symmetric)
    train_pos_src = torch.tensor([u for u, v in train_edges], dtype=torch.int64)
    train_pos_dst = torch.tensor([v for u, v in train_edges], dtype=torch.int64)

    # Exclude full graph positive edges and test negatives during dynamic sampling
    num_nodes = full_graph.number_of_nodes()
    full_edges_set = {tuple(sorted(e)) for e in full_graph.edges()}
    exclude_edges_set = full_edges_set | set(test_neg_edges)

    rng = random.Random(seed)
    history = []

    for epoch in range(1, epochs + 1):
        gcn_encoder.train()
        dot_predictor.train()

        optimizer.zero_grad()

        # Forward pass: GCN Message Passing on training graph
        z = gcn_encoder(dgl_graph, node_features)

        # Positive edge logits
        pos_logits = dot_predictor(z, train_pos_src, train_pos_dst)

        # Dynamic negative edge sampling & logits
        neg_edges = _sample_non_edges(
            num_nodes=num_nodes,
            num_samples=len(train_pos_src),
            exclude_edges=exclude_edges_set,
            rng=rng,
        )

        neg_src = torch.tensor([u for u, v in neg_edges], dtype=torch.int64)
        neg_dst = torch.tensor([v for u, v in neg_edges], dtype=torch.int64)
        neg_logits = dot_predictor(z, neg_src, neg_dst)

        # Compute Binary Cross-Entropy Loss with Logits
        logits = torch.cat([pos_logits, neg_logits])
        labels = torch.cat([
            torch.ones_like(pos_logits),
            torch.zeros_like(neg_logits),
        ])

        loss = criterion(logits, labels)

        # Backpropagation and Parameter Update
        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        history.append(loss_val)

        if epoch % log_interval == 0 or epoch == 1 or epoch == epochs:
            print(f"  Epoch {epoch:03d}/{epochs:03d} | Loss: {loss_val:.4f}")

    return history


@torch.no_grad()
def evaluate_gnn(
    gcn_encoder,
    dot_predictor,
    dgl_graph,
    node_features,
    positive_edges,
    negative_edges,
):
    """
    Evaluate GNN Link Predictor on test pairs using ROC-AUC and AUPRC.
    """
    gcn_encoder.eval()
    dot_predictor.eval()

    z = gcn_encoder(dgl_graph, node_features)

    pos_src = [u for u, v in positive_edges]
    pos_dst = [v for u, v in positive_edges]
    pos_scores = dot_predictor.predict(z, pos_src, pos_dst).cpu().numpy()

    neg_src = [u for u, v in negative_edges]
    neg_dst = [v for u, v in negative_edges]
    neg_scores = dot_predictor.predict(z, neg_src, neg_dst).cpu().numpy()

    return evaluate_metrics(pos_scores, neg_scores)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    # 1.1 ΔΙΑΧΩΡΙΣΜΟΣ ΔΕΔΟΜΕΝΩΝ
    full_graph, node_features = load_cora()
    train_graph, train_edges, test_edges = split_edges(full_graph)

    print("1.1 Διαχωρισμός Δεδομένων")
    print("Κόμβοι (LCC):", full_graph.number_of_nodes())
    print("Χαρακτηριστικά ανά κόμβο:", node_features.shape[1])
    print("Ακμές πλήρους γράφου:", full_graph.number_of_edges())
    print("Training ακμές (θετικές):", len(train_edges))
    print("Test ακμές (θετικές):", len(test_edges))
    print("Training graph connected:", nx.is_connected(train_graph))

    # 1.2 ΑΡΝΗΤΙΚΗ ΔΕΙΓΜΑΤΟΛΗΨΙΑ
    train_neg_edges, test_neg_edges = sample_negative_edges(
        full_graph, train_edges, test_edges
    )

    print("\n1.2 Αρνητική Δειγματοληψία")
    print("Test αρνητικές ακμές:", len(test_neg_edges))
    print("Training αρνητικές ακμές:", len(train_neg_edges))

    # 1.3 ΜΕΤΡΙΚΕΣ ΑΞΙΟΛΟΓΗΣΗΣ
    results_table = {}

    # 2. ΜΕΡΟΣ Α: ΕΥΡΙΣΤΙΚΕΣ ΜΕΘΟΔΟΙ
    heuristics = {
        "Common Neighbors": common_neighbors_score,
        "Jaccard": jaccard_score,
        "Adamic-Adar": adamic_adar_score,
        "Resource Allocation": resource_allocation_score,
        "Rooted PageRank": rooted_page_rank_score,
        "Symmetric Rooted PageRank": symmetric_rooted_page_rank_score,
    }

    print("\n2. Μέρος Α: Ευριστικές Μέθοδοι")
    print("Rooted PageRank parameter: alpha=0.79")
    print("Symmetric Rooted PageRank parameter: alpha=0.90")
    for name, heuristic in heuristics.items():
        metrics = evaluate_heuristic(
            train_graph,
            test_edges,
            test_neg_edges,
            heuristic,
        )
        results_table[name] = metrics
        print(
            f"{name:20s}: AUC = {metrics['auc']:.4f} | "
            f"AUPRC = {metrics['auprc']:.4f}"
        )

    # 3.1 ΕΚΜΑΘΗΣΗ ΕΝΣΩΜΑΤΩΣΕΩΝ
    train_graph_embeddings = learn_node_embeddings(
        train_graph,
        dimensions=256,
        num_walks=20,
        window=10,
        epochs=5,
        p=1.0,
        q=0.25,
    )

    print("\n3.1 Εκμάθηση Ενσωματώσεων")
    print("Μέθοδος: Node2Vec με p=1.0, q=0.25 (DFS-style random walks)")
    print("Training graph embedding shape:", tuple(train_graph_embeddings.shape))

    # 3.2 ΠΡΟΒΛΕΨΗ ΣΥΝΔΕΣΜΩΝ ΜΕ MLP
    train_loss, train_metrics = evaluate_embedding_mlp(
        train_graph_embeddings,
        train_edges,
        train_neg_edges,
        test_edges,
        test_neg_edges,
    )

    print("\n3.2 Πρόβλεψη Συνδέσμων με MLP")
    print("Edge embeddings: Hadamard + sum")
    print("Αρχιτεκτονική: 512 -> 256 -> 1")
    print("Hyperparameters: epochs=200, learning_rate=0.001")
    print(
        f"Training loss={train_loss:.4f} | Test set: "
        f"AUC={train_metrics['auc']:.4f}, "
        f"AUPRC={train_metrics['auprc']:.4f}"
    )
    results_table["Node2Vec + MLP (Train Graph)"] = train_metrics

    # 4. ΜΕΡΟΣ Γ: End-to-End GNN για Link Prediction
    # 4.1 GCN Encoder
    torch.manual_seed(SEED)
    random.seed(SEED)
    dgl_train_graph = build_dgl_graph(train_graph)
    in_feats = node_features.shape[1]
    gcn_encoder = GCNEncoder(
        in_feats=in_feats,
        hidden_feats=64,
        out_feats=32,
        num_layers=1,
        dropout=0.1,
    )

    # 4.2 Predictor
    dot_predictor = DotPredictor()

    # 4.3 Προπόνηση & Αξιολόγηση
    print("\n4. Μέρος Γ: End-to-End GNN για Link Prediction")
    print("Εκπαίδευση GNN με Dynamic Negative Sampling ανά εποχή και BCEWithLogitsLoss...")
    train_gnn_link_predictor(
        gcn_encoder=gcn_encoder,
        dot_predictor=dot_predictor,
        dgl_graph=dgl_train_graph,
        node_features=node_features,
        train_edges=train_edges,
        full_graph=full_graph,
        test_neg_edges=test_neg_edges,
        epochs=300,
        lr=0.02,
        weight_decay=0.0,
        seed=SEED,
        log_interval=50,
    )

    gnn_metrics = evaluate_gnn(
        gcn_encoder=gcn_encoder,
        dot_predictor=dot_predictor,
        dgl_graph=dgl_train_graph,
        node_features=node_features,
        positive_edges=test_edges,
        negative_edges=test_neg_edges,
    )
    results_table["End-to-End GNN (GCN + Dot)"] = gnn_metrics

    print("-" * 15)
    print("ΣΥΓΚΡΙΤΙΚΟΣ ΠΙΝΑΚΑΣ ΑΠΟΤΕΛΕΣΜΑΤΩΝ (Test Set)")
    print(f"{'Μέθοδος':<32} | {'ROC-AUC':<10} | {'AUPRC':<10}")
    print("-" * 58)
    for method_name, scores in results_table.items():
        print(f"{method_name:<32} | {scores['auc']:<10.4f} | {scores['auprc']:<10.4f}")
    print("-" * 58)


if __name__ == "__main__":
    main()
