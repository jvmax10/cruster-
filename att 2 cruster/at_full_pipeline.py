import argparse
import gzip
import os
from collections import Counter
from itertools import product
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.feature_extraction import DictVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
from sklearn.cluster import (KMeans, MiniBatchKMeans, AgglomerativeClustering,
                             DBSCAN, OPTICS, Birch)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, f1_score
from scipy.optimize import linear_sum_assignment
import scipy.sparse as sp
import warnings
warnings.filterwarnings("ignore")

AA = list("ACDEFGHIKLMNPQRSTVWY")
AA_SET = set(AA)

# --- Leitura tolerante do FASTA ---
def parse_fasta(fasta_path):
    opener = gzip.open if fasta_path.endswith(".gz") else open
    if not os.path.exists(fasta_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {fasta_path}")
    header = None
    seq_parts = []
    with opener(fasta_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip().upper().replace(" ", "")
            if not line:
                continue
            if line.startswith(">"):
                if header and seq_parts:
                    seq = "".join(seq_parts)
                    seq = "".join([c for c in seq if c in AA_SET])
                    if len(seq) >= 4:
                        yield header, seq
                header = line[1:].strip()
                seq_parts = []
            else:
                seq_parts.append(line)
        if header and seq_parts:
            seq = "".join(seq_parts)
            seq = "".join([c for c in seq if c in AA_SET])
            if len(seq) >= 4:
                yield header, seq

# --- Funções de extração de atributos ---
def extract_label_from_header(header):
    first = header.split()[0]
    cls = first.split('.')[0]
    return cls

def generate_2x2_features(seq, skip):
    feats = Counter()
    L = len(seq)
    window_len = 2 + skip + 2
    if L < window_len:
        return feats
    for i in range(0, L - window_len + 1):
        pair1 = seq[i:i+2]
        pair2 = seq[i+2+skip:i+2+skip+2]
        if len(pair1) == 2 and len(pair2) == 2:
            key = f"{pair1}_{skip}_{pair2}"
            feats[key] += 1
    return feats

# --- Construção da matriz binária ---
def build_feature_matrix(fasta_path, skip=1, sample_limit=None):
    seq_ids, labels, feat_dicts = [], [], []
    for idx, (hdr, seq) in enumerate(tqdm(parse_fasta(fasta_path), desc="Parsing FASTA")):
        if sample_limit and idx >= sample_limit:
            break
        lbl = extract_label_from_header(hdr)
        d = generate_2x2_features(seq, skip)
        if not d:
            continue
        feat_dicts.append({k: 1 for k in d.keys()})
        seq_ids.append(hdr)
        labels.append(lbl)

    if not feat_dicts:
        raise ValueError("Nenhuma sequência válida encontrada no arquivo FASTA.")

    dv = DictVectorizer(sparse=True)
    X = dv.fit_transform(feat_dicts)
    col_counts = np.array((X > 0).sum(axis=0)).ravel()
    keep_mask = col_counts >= 1
    X = X[:, keep_mask]

    print(f"Total de sequências válidas: {len(seq_ids)}")
    print(f"Total de atributos gerados: {X.shape[1]}")
    return X.tocsr(), labels, seq_ids, dv

# --- Redução de dimensionalidade PCA (SVD) ---
def reduce_dimensionality(X, n_components=300):
    if X.shape[1] < 2:
        raise ValueError(f"Matriz possui apenas {X.shape[1]} atributos — mínimo de 2 necessário para SVD.")
    svd = TruncatedSVD(n_components=min(n_components, X.shape[1]-1), random_state=42)
    Xred = svd.fit_transform(X)
    Xred = Normalizer().fit_transform(Xred)
    return Xred

# --- Avaliação de Clusters ---
def best_map(true_labels, pred_labels):
    true_u = list(set(true_labels))
    pred_u = list(set(pred_labels))
    cont = np.zeros((len(pred_u), len(true_u)), dtype=int)
    true_idx = {v:i for i,v in enumerate(true_u)}
    pred_idx = {v:i for i,v in enumerate(pred_u)}
    for t, p in zip(true_labels, pred_labels):
        cont[pred_idx[p], true_idx[t]] += 1
    row_ind, col_ind = linear_sum_assignment(-cont)
    mapping = {pred_u[r]: true_u[c] for r,c in zip(row_ind, col_ind)}
    mapped = [mapping.get(p, None) for p in pred_labels]
    return mapped

def evaluate_clustering(Xred, true_labels, alg_name, pred_labels):
    res = {'alg': alg_name}
    n_samples = len(true_labels)
    unique_clusters = len(set(pred_labels))
    try:
        res['silhouette'] = silhouette_score(Xred, pred_labels) if 1 < unique_clusters < n_samples else np.nan
    except:
        res['silhouette'] = np.nan
    try:
        res['calinski'] = calinski_harabasz_score(Xred, pred_labels) if unique_clusters > 1 else np.nan
    except:
        res['calinski'] = np.nan
    try:
        res['davies'] = davies_bouldin_score(Xred, pred_labels) if unique_clusters > 1 else np.nan
    except:
        res['davies'] = np.nan
    mapped = best_map(true_labels, pred_labels)
    valid_idx = [i for i,m in enumerate(mapped) if m is not None]
    if valid_idx:
        y_true = [true_labels[i] for i in valid_idx]
        y_pred = [mapped[i] for i in valid_idx]
        try:
            res['f1_macro'] = f1_score(y_true, y_pred, average='macro')
            res['f1_weighted'] = f1_score(y_true, y_pred, average='weighted')
        except:
            res['f1_macro'] = res['f1_weighted'] = np.nan
    else:
        res['f1_macro'] = res['f1_weighted'] = np.nan
    res['n_clusters'] = unique_clusters
    return res

# --- Execução dos algoritmos de clustering ---
def run_all_clustering(Xred, labels, out_csv="clustering_results.csv"):
    rows = []
    n_clusters_list = [5, 10, 20, 50]
    for n in n_clusters_list:
        km = KMeans(n_clusters=n, random_state=42)
        rows.append(evaluate_clustering(Xred, labels, f"KMeans_{n}", km.fit_predict(Xred)))

        mb = MiniBatchKMeans(n_clusters=n, random_state=42)
        rows.append(evaluate_clustering(Xred, labels, f"MiniBatchKMeans_{n}", mb.fit_predict(Xred)))

        agg = AgglomerativeClustering(n_clusters=n)
        rows.append(evaluate_clustering(Xred, labels, f"Agglomerative_{n}", agg.fit_predict(Xred)))

        gm = GaussianMixture(n_components=n, random_state=42)
        rows.append(evaluate_clustering(Xred, labels, f"GMM_{n}", gm.fit_predict(Xred)))

        br = Birch(n_clusters=n)
        rows.append(evaluate_clustering(Xred, labels, f"Birch_{n}", br.fit_predict(Xred)))

    # Outros métodos não baseados em n_clusters fixo
    db = DBSCAN(eps=0.5, min_samples=5)
    rows.append(evaluate_clustering(Xred, labels, "DBSCAN", db.fit_predict(Xred)))

    opt = OPTICS(min_samples=10)
    rows.append(evaluate_clustering(Xred, labels, "OPTICS", opt.fit_predict(Xred)))

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df

# --- Sugere melhor algoritmo ---
def suggest_best(df):
    metrics = ['silhouette', 'calinski', 'davies']
    corr = df[[*metrics, 'f1_macro']].corr(method='pearson')
    print("\nCorrelação entre métricas internas e F1:")
    print(corr['f1_macro'].drop('f1_macro').sort_values(ascending=False))

    df2 = df.copy()
    df2['davies_inv'] = -df2['davies']
    df2['score_interno'] = df2[['silhouette', 'calinski', 'davies_inv']].mean(axis=1)

    best = df2.sort_values('score_interno', ascending=False).iloc[0]
    print("\nMelhor configuração encontrada:", best.to_dict())
    return df2, best

# --- Pipeline principal ---
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--skip", type=int, default=1)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--components", type=int, default=300)
    args = parser.parse_args()

    print(f"Lendo arquivo: {args.fasta}")
    X, labels, ids, dv = build_feature_matrix(args.fasta, skip=args.skip, sample_limit=args.sample)

    print("Reduzindo dimensionalidade...")
    Xred = reduce_dimensionality(X, args.components)

    print("Executando algoritmos de clustering...")
    df = run_all_clustering(Xred, labels)

    df2, best = suggest_best(df)
    df2.to_csv("clustering_results.csv", index=False)
    print("\nResultados salvos em clustering_results.csv")

    # --- Visualização dos resultados ---
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(14,6))
    sns.lineplot(data=df2, x='alg', y='silhouette', marker='o', label='Silhouette')
    sns.lineplot(data=df2, x='alg', y='calinski', marker='o', label='Calinski')
    sns.lineplot(data=df2, x='alg', y='davies_inv', marker='o', label='-Davies')

    plt.xticks(rotation=45)
    plt.title('Métricas internas por algoritmo')
    plt.ylabel('Valor da métrica interna')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(14,4))
    sns.barplot(data=df2, x='alg', y='f1_macro')
    plt.xticks(rotation=45)
    plt.title('F1-Score (métrica externa) por algoritmo')
    plt.ylabel('F1 Macro')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
