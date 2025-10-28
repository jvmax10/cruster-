# at_full_pipeline.py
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
                             DBSCAN, OPTICS, Birch, SpectralClustering)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, f1_score
from scipy.optimize import linear_sum_assignment
import scipy.sparse as sp
import warnings
warnings.filterwarnings("ignore")

AA = list("ACDEFGHIKLMNPQRSTVWY")
AA_SET = set(AA)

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

def extract_label_from_header(header):
    # Ajuste conforme seu header; por padrão pega token inicial como classe (ex: "a.1.1.1" -> "a")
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

def build_feature_matrix(fasta_path, skip=1, sample_limit=None, full_features=False):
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
    X = dv.fit_transform(feat_dicts)  # shape: (n_samples, n_features_observed)
    print(f"features observadas: {len(dv.feature_names_)}")

    if full_features:
        # construir matriz com todas combinações possíveis (pode ser grande)
        print("Construindo matriz completa com todas combinações possíveis (isto pode consumir muita RAM)...")
        pairs = [''.join(p) for p in product(AA, repeat=2)]
        all_keys = [f"{p1}_{skip}_{p2}" for p1 in pairs for p2 in pairs]  # 160k
        # map observed column indices to positions in full vector
        full_idx = {k:i for i,k in enumerate(all_keys)}
        n_samples = X.shape[0]
        n_full = len(all_keys)
        # criar CSR vazio
        rows, cols, data = [], [], []
        for i, d in enumerate(feat_dicts):
            for k in d.keys():
                j = full_idx.get(k)
                if j is not None:
                    rows.append(i); cols.append(j); data.append(1)
        from scipy.sparse import csr_matrix
        X_full = csr_matrix((data, (rows, cols)), shape=(n_samples, n_full), dtype=np.uint8)
        X = X_full
        print(f"Matriz completa: {X.shape}")
    else:
        col_counts = np.array((X > 0).sum(axis=0)).ravel()
        keep_mask = col_counts >= 1
        X = X[:, keep_mask]

    print(f"Total de sequências válidas: {len(seq_ids)}")
    print(f"Total de atributos finais: {X.shape[1]}")
    return X.tocsr(), labels, seq_ids, dv

def reduce_dimensionality(X, n_components=300):
    if X.shape[1] < 2:
        raise ValueError(f"Matriz possui apenas {X.shape[1]} atributos — mínimo de 2 necessário para SVD.")
    n_comp = min(n_components, X.shape[1]-1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    Xred = svd.fit_transform(X)
    Xred = Normalizer().fit_transform(Xred)
    return Xred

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

def run_all_clustering(Xred, labels, out_csv="clustering_results.csv"):
    rows = []
    n_clusters_list = [5,7,10,20,50]
    # KMeans family
    for n in n_clusters_list:
        km = KMeans(n_clusters=n, n_init=20, random_state=42)
        pred = km.fit_predict(Xred)
        rows.append(evaluate_clustering(Xred, labels, f"KMeans_{n}", pred))
        mb = MiniBatchKMeans(n_clusters=n, batch_size=1024, random_state=42)
        pred = mb.fit_predict(Xred)
        rows.append(evaluate_clustering(Xred, labels, f"MiniBatchKMeans_{n}", pred))
        agg = AgglomerativeClustering(n_clusters=n, linkage='ward')
        pred = agg.fit_predict(Xred)
        rows.append(evaluate_clustering(Xred, labels, f"Agglomerative_ward_{n}", pred))
        agg_avg = AgglomerativeClustering(n_clusters=n, linkage='average')
        pred = agg_avg.fit_predict(Xred)
        rows.append(evaluate_clustering(Xred, labels, f"Agglomerative_avg_{n}", pred))
    # DBSCAN / OPTICS
    for eps in [0.3,0.5,0.7]:
        db = DBSCAN(eps=eps, min_samples=5)
        pred = db.fit_predict(Xred)
        rows.append(evaluate_clustering(Xred, labels, f"DBSCAN_eps{eps}", pred))
    for mins in [5,10]:
        opt = OPTICS(min_samples=mins)
        pred = opt.fit_predict(Xred)
        rows.append(evaluate_clustering(Xred, labels, f"OPTICS_min{mins}", pred))
    # Birch
    for n in n_clusters_list:
        br = Birch(n_clusters=n)
        pred = br.fit_predict(Xred)
        rows.append(evaluate_clustering(Xred, labels, f"Birch_{n}", pred))
    # Spectral (cuidado - pesado)
    for n in [5,7,10]:
        try:
            spc = SpectralClustering(n_clusters=n, assign_labels='kmeans', random_state=42, n_init=5)
            pred = spc.fit_predict(Xred)
            rows.append(evaluate_clustering(Xred, labels, f"Spectral_{n}", pred))
        except Exception as e:
            print("Spectral failed:", e)
    # GMM
    for n in [5,7,10]:
        gm = GaussianMixture(n_components=n, random_state=42)
        pred = gm.fit_predict(Xred)
        rows.append(evaluate_clustering(Xred, labels, f"GMM_{n}", pred))

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df

def suggest_best(df):
    # calcula correlação de métricas internas com f1_macro
    metrics = ['silhouette','calinski','davies']
    corr = df[[*metrics,'f1_macro']].corr(method='pearson')
    print("\nCorrelação entre métricas internas e F1 (pearson):")
    print(corr['f1_macro'].drop('f1_macro').sort_values(ascending=False))
    # escolher métrica interna mais correlacionada (em módulo para davies: menor é melhor)
    # para simplicidade, consider silhouette e calinski (davies é invertido)
    # vamos transformar davies por -davies para comparações (maior melhor)
    df2 = df.copy()
    df2['davies_inv'] = -df2['davies']
    df2['best_internal_score'] = df2[['silhouette','calinski','davies_inv']].mean(axis=1, skipna=True)
    best_row = df2.sort_values(by='best_internal_score', ascending=False).iloc[0]
    print("\nMelhor configuração segundo agregação interna:", best_row.to_dict())
    return corr, best_row

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--skip", type=int, default=1)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--components", type=int, default=300)
    parser.add_argument("--full_features", action='store_true', help="Gerar matriz com todas combinações possíveis (muito grande)")
    args = parser.parse_args()

    print("Lendo FASTA...")
    X, labels, ids, dv = build_feature_matrix(args.fasta, skip=args.skip, sample_limit=args.sample, full_features=args.full_features)
    print("Reduzindo dimensionalidade...")
    Xred = reduce_dimensionality(X, n_components=args.components)
    print("Executando todos os algoritmos de clustering...")
    df = run_all_clustering(Xred, labels, out_csv="clustering_results.csv")
    print("Resultados salvo em clustering_results.csv")
    corr, best = suggest_best(df)
    print("\nTop 10 por F1:")
    print(df.sort_values(by='f1_macro', ascending=False).head(10))

if __name__ == "__main__":
    main()

