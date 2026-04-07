import argparse
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from models import HeteGAT_multi
from utils import process


tf.compat.v1.disable_eager_execution()


META_COLUMNS = {'eid', 'event_dt', 'y_label', 'record_type'}
STATIC_PATTERN = re.compile(r'^\d+(?:\.\d+)+$')


@dataclass
class EHRGraphData:
    disease: str
    input_label: str
    fusion_mode: str
    patient_ids: np.ndarray
    feature_views: List[np.ndarray]
    adjacency_views: List[np.ndarray]
    static_features: Optional[np.ndarray]
    labels_binary: np.ndarray
    labels_onehot: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    summary: Dict[str, object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run HAN on longitudinal EHR data.')
    parser.add_argument('--data-path', type=str, help='Single CSV file to run.')
    parser.add_argument('--data-dir', type=str, default='ehr_sample_data', help='Directory that contains disease CSV files.')
    parser.add_argument('--output-path', type=str, default='results/han_results.csv', help='CSV path for result table.')
    parser.add_argument('--fusion-mode', choices=['auto', 'none', 'early', 'late'], default='auto')
    parser.add_argument('--k-neighbors', type=int, default=5, help='Top-k patient neighbors per view.')
    parser.add_argument('--recent-k', type=int, default=5, help='Recent visit window for the recent view.')
    parser.add_argument('--train-ratio', type=float, default=0.6)
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--learning-rate', type=float, default=0.005)
    parser.add_argument('--l2-coef', type=float, default=0.001)
    parser.add_argument('--hid-units', type=int, default=8)
    parser.add_argument('--num-heads', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dry-run', action='store_true', help='Only inspect and preprocess data without training.')
    return parser.parse_args()


def detect_static_columns(columns: Sequence[str]) -> List[str]:
    return [col for col in columns if col not in META_COLUMNS and (col.startswith('f.') or STATIC_PATTERN.match(col))]


def detect_icd_columns(columns: Sequence[str], static_columns: Sequence[str]) -> List[str]:
    static_set = set(static_columns)
    return [col for col in columns if col not in META_COLUMNS and col not in static_set]


def infer_input_label(path: Path) -> str:
    name = path.name.lower()
    if 'icd_static' in name:
        return 'icd + static'
    if 'icd_only' in name:
        return 'icd only'
    return 'unknown'


def infer_disease_name(path: Path) -> str:
    match = re.match(r'dataset_(.+?)_(?:icd_only|icd_static)', path.stem)
    if match:
        return match.group(1)
    return path.stem


def resolve_input_files(args: argparse.Namespace) -> List[Path]:
    if args.data_path:
        return [Path(args.data_path)]
    data_dir = Path(args.data_dir)
    return sorted(data_dir.glob('dataset_*.csv'))


def clean_numeric_matrix(frame: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    if not columns:
        return np.zeros((len(frame), 0), dtype=np.float32)
    matrix = frame.loc[:, columns].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    return matrix


def zscore(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix.astype(np.float32)
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return ((matrix - mean) / std).astype(np.float32)


def l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def build_patient_views(
    df: pd.DataFrame,
    icd_columns: Sequence[str],
    static_columns: Sequence[str],
    recent_k: int,
) -> Tuple[np.ndarray, List[np.ndarray], Optional[np.ndarray]]:
    patient_ids = []
    ever_view = []
    count_view = []
    recent_view = []
    static_view = []

    ordered = df.sort_values(['eid', 'event_dt']).copy()
    for eid, group in ordered.groupby('eid', sort=True):
        feature_group = group
        if 'record_type' in group.columns and (group['record_type'] == 'x_row').any():
            feature_group = group[group['record_type'] == 'x_row']

        icd_matrix = clean_numeric_matrix(feature_group, icd_columns)
        if icd_matrix.shape[0] == 0:
            continue

        binary_visits = (icd_matrix > 0).astype(np.float32)
        patient_ids.append(eid)
        ever_view.append(binary_visits.max(axis=0))
        count_view.append(np.log1p(icd_matrix.sum(axis=0)))
        recent_slice = binary_visits[-recent_k:] if binary_visits.shape[0] > recent_k else binary_visits
        recent_view.append(recent_slice.mean(axis=0))

        if static_columns:
            static_matrix = clean_numeric_matrix(group.iloc[[0]], static_columns)
            static_view.append(static_matrix[0])

    patient_ids_np = np.asarray(patient_ids)
    view_list = [
        np.asarray(ever_view, dtype=np.float32),
        np.asarray(count_view, dtype=np.float32),
        np.asarray(recent_view, dtype=np.float32),
    ]
    static_np = None
    if static_columns:
        static_np = zscore(np.asarray(static_view, dtype=np.float32))
    return patient_ids_np, view_list, static_np


def patient_labels(df: pd.DataFrame, patient_ids: np.ndarray) -> np.ndarray:
    label_map = (
        df.groupby('eid')['y_label']
        .agg(lambda s: int(pd.to_numeric(s, errors='coerce').dropna().max()))
        .to_dict()
    )
    labels = np.asarray([label_map[int(eid)] for eid in patient_ids], dtype=np.int32)
    return labels


def one_hot_binary(labels: np.ndarray) -> np.ndarray:
    output = np.zeros((labels.shape[0], 2), dtype=np.float32)
    output[np.arange(labels.shape[0]), labels] = 1.0
    return output


def compute_knn_adjacency(features: np.ndarray, k_neighbors: int) -> np.ndarray:
    num_nodes = features.shape[0]
    if num_nodes == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if num_nodes == 1:
        return np.eye(1, dtype=np.float32)

    normalized = l2_normalize_rows(features)
    similarity = normalized @ normalized.T
    np.fill_diagonal(similarity, -np.inf)

    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    k = min(k_neighbors, num_nodes - 1)
    if k <= 0:
        return np.eye(num_nodes, dtype=np.float32)

    for row in range(num_nodes):
        neighbor_idx = np.argpartition(similarity[row], -k)[-k:]
        adjacency[row, neighbor_idx] = 1.0
    adjacency = np.maximum(adjacency, adjacency.T)
    np.fill_diagonal(adjacency, 1.0)
    return adjacency


def split_class_indices(indices: np.ndarray, train_ratio: float, val_ratio: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    total = len(indices)
    if total < 3:
        raise ValueError('Each class needs at least 3 patients to create train/val/test splits.')

    n_train = max(1, int(math.floor(total * train_ratio)))
    n_val = max(1, int(math.floor(total * val_ratio)))
    if n_train + n_val >= total:
        n_val = 1
        n_train = total - n_val - 1
    n_test = total - n_train - n_val
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError('Unable to create non-empty train/val/test split for one class.')

    return (
        indices[:n_train],
        indices[n_train:n_train + n_val],
        indices[n_train + n_val:],
    )


def build_masks(labels: np.ndarray, train_ratio: float, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_classes = np.unique(labels)
    if unique_classes.shape[0] < 2:
        raise ValueError('Need at least two classes to train/evaluate HAN.')

    rng = np.random.default_rng(seed)
    train_idx_all, val_idx_all, test_idx_all = [], [], []
    for cls in sorted(unique_classes.tolist()):
        cls_indices = np.where(labels == cls)[0]
        rng.shuffle(cls_indices)
        train_idx, val_idx, test_idx = split_class_indices(cls_indices, train_ratio, val_ratio)
        train_idx_all.append(train_idx)
        val_idx_all.append(val_idx)
        test_idx_all.append(test_idx)

    def to_mask(parts: Sequence[np.ndarray]) -> np.ndarray:
        mask = np.zeros(labels.shape[0], dtype=np.int32)
        if parts:
            merged = np.concatenate(parts)
            mask[merged] = 1
        return mask

    return to_mask(train_idx_all), to_mask(val_idx_all), to_mask(test_idx_all)


def choose_fusion_mode(input_label: str, requested_mode: str) -> str:
    if input_label == 'icd only':
        return 'none'
    if requested_mode == 'auto':
        return 'late' if input_label != 'icd only' else 'none'
    return requested_mode


def prepare_graph_data(csv_path: Path, args: argparse.Namespace) -> EHRGraphData:
    df = pd.read_csv(csv_path)
    df['event_dt'] = pd.to_datetime(df['event_dt'], errors='coerce')
    df = df.sort_values(['eid', 'event_dt']).reset_index(drop=True)

    static_columns = detect_static_columns(df.columns)
    icd_columns = detect_icd_columns(df.columns, static_columns)

    disease = infer_disease_name(csv_path)
    input_label = infer_input_label(csv_path)
    fusion_mode = choose_fusion_mode(input_label, args.fusion_mode)

    patient_ids, feature_views, static_features = build_patient_views(df, icd_columns, static_columns, args.recent_k)
    labels_binary = patient_labels(df, patient_ids)
    labels_onehot = one_hot_binary(labels_binary)
    try:
        train_mask, val_mask, test_mask = build_masks(labels_binary, args.train_ratio, args.val_ratio, args.seed)
    except ValueError:
        if not args.dry_run:
            raise
        train_mask = np.zeros(labels_binary.shape[0], dtype=np.int32)
        val_mask = np.zeros(labels_binary.shape[0], dtype=np.int32)
        test_mask = np.zeros(labels_binary.shape[0], dtype=np.int32)

    # HAN 仍然使用 patient graph；这里只是把 longitudinal history 摘要成多个视图。
    model_views = [l2_normalize_rows(view) for view in feature_views]
    if input_label == 'icd + static' and fusion_mode == 'early' and static_features is not None:
        model_views = [np.concatenate([view, static_features], axis=1).astype(np.float32) for view in model_views]

    adjacency_views = [compute_knn_adjacency(view, args.k_neighbors) for view in model_views]

    summary = {
        'rows': int(df.shape[0]),
        'patients': int(patient_ids.shape[0]),
        'icd_columns': int(len(icd_columns)),
        'static_columns': int(len(static_columns)),
        'positive_patients': int(labels_binary.sum()),
        'negative_patients': int((1 - labels_binary).sum()),
        'input_label': input_label,
        'fusion_mode': fusion_mode,
    }

    return EHRGraphData(
        disease=disease,
        input_label=input_label,
        fusion_mode=fusion_mode,
        patient_ids=patient_ids,
        feature_views=model_views,
        adjacency_views=adjacency_views,
        static_features=static_features,
        labels_binary=labels_binary,
        labels_onehot=labels_onehot,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        summary=summary,
    )


def feed_dict_for_graph(
    feature_inputs: Sequence[tf.Tensor],
    bias_inputs: Sequence[tf.Tensor],
    feature_views: Sequence[np.ndarray],
    bias_views: Sequence[np.ndarray],
    label_input: tf.Tensor,
    mask_input: tf.Tensor,
    labels_onehot: np.ndarray,
    mask: np.ndarray,
    is_train_input: tf.Tensor,
    attn_drop_input: tf.Tensor,
    ffd_drop_input: tf.Tensor,
    is_train: bool,
    static_input: Optional[tf.Tensor] = None,
    static_features: Optional[np.ndarray] = None,
) -> Dict[tf.Tensor, np.ndarray]:
    fd = {}
    for placeholder, view in zip(feature_inputs, feature_views):
        fd[placeholder] = view[np.newaxis, :, :]
    for placeholder, view in zip(bias_inputs, bias_views):
        fd[placeholder] = view[np.newaxis, :, :]
    fd[label_input] = labels_onehot[np.newaxis, :, :]
    fd[mask_input] = mask[np.newaxis, :]
    fd[is_train_input] = is_train
    fd[attn_drop_input] = 0.5 if is_train else 0.0
    fd[ffd_drop_input] = 0.5 if is_train else 0.0
    if static_input is not None and static_features is not None:
        fd[static_input] = static_features
    return fd


def masked_binary_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (y_score >= threshold).astype(np.int32)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / max(1, len(y_true))
    auc = binary_auc(y_true, y_score)
    return {
        'f1': float(f1),
        'auc': float(auc) if not np.isnan(auc) else np.nan,
        'acc': float(acc),
        'precision': float(precision),
    }


def binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(np.int32)
    y_score = np.asarray(y_score).astype(np.float64)
    pos = int(np.sum(y_true == 1))
    neg = int(np.sum(y_true == 0))
    if pos == 0 or neg == 0:
        return np.nan

    order = np.argsort(y_score)
    sorted_scores = y_score[order]
    ranks = np.zeros_like(sorted_scores, dtype=np.float64)

    start = 0
    while start < len(sorted_scores):
        end = start
        while end + 1 < len(sorted_scores) and sorted_scores[end + 1] == sorted_scores[start]:
            end += 1
        avg_rank = (start + end + 2) / 2.0
        ranks[start:end + 1] = avg_rank
        start = end + 1

    original_ranks = np.zeros_like(ranks)
    original_ranks[order] = ranks
    pos_ranks = original_ranks[y_true == 1].sum()
    return (pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg)


def train_and_evaluate(graph_data: EHRGraphData, args: argparse.Namespace, output_dir: Path) -> Dict[str, object]:
    tf.compat.v1.reset_default_graph()
    num_nodes = graph_data.feature_views[0].shape[0]
    num_classes = graph_data.labels_onehot.shape[1]
    ft_sizes = [view.shape[1] for view in graph_data.feature_views]
    bias_views = [process.adj_to_bias(adj[np.newaxis, :, :], [num_nodes], nhood=1)[0] for adj in graph_data.adjacency_views]

    static_input_enabled = graph_data.input_label == 'icd + static' and graph_data.fusion_mode == 'late'
    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_file = checkpoint_dir / f'han_{graph_data.disease}_{graph_data.input_label.replace(" ", "_")}_{graph_data.fusion_mode}.ckpt'

    config = tf.compat.v1.ConfigProto()
    config.gpu_options.allow_growth = True

    with tf.Graph().as_default():
        feature_inputs = [
            tf.compat.v1.placeholder(
                dtype=tf.float32,
                shape=(1, num_nodes, ft_size),
                name=f'ftr_in_{idx}',
            )
            for idx, ft_size in enumerate(ft_sizes)
        ]
        bias_inputs = [
            tf.compat.v1.placeholder(
                dtype=tf.float32,
                shape=(1, num_nodes, num_nodes),
                name=f'bias_in_{idx}',
            )
            for idx in range(len(bias_views))
        ]
        label_input = tf.compat.v1.placeholder(dtype=tf.float32, shape=(1, num_nodes, num_classes), name='labels')
        mask_input = tf.compat.v1.placeholder(dtype=tf.int32, shape=(1, num_nodes), name='mask')
        attn_drop_input = tf.compat.v1.placeholder(dtype=tf.float32, shape=(), name='attn_drop')
        ffd_drop_input = tf.compat.v1.placeholder(dtype=tf.float32, shape=(), name='ffd_drop')
        is_train_input = tf.compat.v1.placeholder(dtype=tf.bool, shape=(), name='is_train')
        static_input = None
        if static_input_enabled and graph_data.static_features is not None:
            static_input = tf.compat.v1.placeholder(
                dtype=tf.float32,
                shape=(num_nodes, graph_data.static_features.shape[1]),
                name='static_input',
            )

        logits, _, _ = HeteGAT_multi.inference(
            feature_inputs,
            num_classes,
            num_nodes,
            is_train_input,
            attn_drop_input,
            ffd_drop_input,
            bias_mat_list=bias_inputs,
            hid_units=[args.hid_units],
            n_heads=[args.num_heads, 1],
            residual=False,
            activation=tf.nn.elu,
            static_inputs=static_input,
            fusion_mode=graph_data.fusion_mode,
        )

        logits_reshaped = tf.reshape(logits, [-1, num_classes])
        labels_reshaped = tf.reshape(label_input, [-1, num_classes])
        mask_reshaped = tf.reshape(mask_input, [-1])
        loss = HeteGAT_multi.masked_softmax_cross_entropy(logits_reshaped, labels_reshaped, mask_reshaped)
        train_op = HeteGAT_multi.training(loss, args.learning_rate, args.l2_coef)
        probabilities = tf.nn.softmax(logits_reshaped, axis=-1)
        saver = tf.compat.v1.train.Saver()
        init_op = tf.compat.v1.global_variables_initializer()

        best_val_loss = np.inf
        best_epoch = -1
        patience_counter = 0

        with tf.compat.v1.Session(config=config) as session:
            session.run(init_op)

            for epoch in range(args.epochs):
                train_feed = feed_dict_for_graph(
                    feature_inputs,
                    bias_inputs,
                    graph_data.feature_views,
                    bias_views,
                    label_input,
                    mask_input,
                    graph_data.labels_onehot,
                    graph_data.train_mask,
                    is_train_input,
                    attn_drop_input,
                    ffd_drop_input,
                    is_train=True,
                    static_input=static_input,
                    static_features=graph_data.static_features,
                )
                session.run(train_op, feed_dict=train_feed)

                val_feed = feed_dict_for_graph(
                    feature_inputs,
                    bias_inputs,
                    graph_data.feature_views,
                    bias_views,
                    label_input,
                    mask_input,
                    graph_data.labels_onehot,
                    graph_data.val_mask,
                    is_train_input,
                    attn_drop_input,
                    ffd_drop_input,
                    is_train=False,
                    static_input=static_input,
                    static_features=graph_data.static_features,
                )
                val_loss = session.run(loss, feed_dict=val_feed)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    patience_counter = 0
                    saver.save(session, str(checkpoint_file))
                else:
                    patience_counter += 1
                    if patience_counter >= args.patience:
                        break

            saver.restore(session, str(checkpoint_file))
            test_feed = feed_dict_for_graph(
                feature_inputs,
                bias_inputs,
                graph_data.feature_views,
                bias_views,
                label_input,
                mask_input,
                graph_data.labels_onehot,
                graph_data.test_mask,
                is_train_input,
                attn_drop_input,
                ffd_drop_input,
                is_train=False,
                static_input=static_input,
                static_features=graph_data.static_features,
            )
            prob_array = session.run(probabilities, feed_dict=test_feed)[:, 1]

    test_indices = np.where(graph_data.test_mask == 1)[0]
    y_true = graph_data.labels_binary[test_indices]
    y_score = prob_array[test_indices]
    metrics = masked_binary_metrics(y_true, y_score)
    metrics['best_epoch'] = best_epoch
    return metrics


def run_one_file(csv_path: Path, args: argparse.Namespace) -> Dict[str, object]:
    graph_data = prepare_graph_data(csv_path, args)
    print(f'\n[Data Summary] {csv_path.name}')
    for key, value in graph_data.summary.items():
        print(f'  - {key}: {value}')

    result = {
        'model': 'HAN',
        'Input': graph_data.input_label,
        'disease': graph_data.disease,
        'fusion_mode': graph_data.fusion_mode,
        'f1': np.nan,
        'auc': np.nan,
        'acc': np.nan,
        'precision': np.nan,
        'error': '',
    }

    if args.dry_run:
        return result

    output_dir = Path(args.output_path).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = train_and_evaluate(graph_data, args, output_dir)
    result.update(metrics)
    return result


def main() -> None:
    args = parse_args()
    file_list = resolve_input_files(args)
    if not file_list:
        raise FileNotFoundError('No input CSV files found for HAN EHR experiment.')

    results = []
    for csv_path in file_list:
        try:
            results.append(run_one_file(csv_path, args))
        except Exception as exc:  # noqa: BLE001 - keep experiment loop robust
            disease = infer_disease_name(csv_path)
            input_label = infer_input_label(csv_path)
            fusion_mode = choose_fusion_mode(input_label, args.fusion_mode)
            results.append(
                {
                    'model': 'HAN',
                    'Input': input_label,
                    'disease': disease,
                    'fusion_mode': fusion_mode,
                    'f1': np.nan,
                    'auc': np.nan,
                    'acc': np.nan,
                    'precision': np.nan,
                    'error': str(exc),
                }
            )
            print(f'[Error] {csv_path.name}: {exc}')

    result_df = pd.DataFrame(results)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    print(f'\nSaved results to {output_path.resolve()}')
    print(result_df.to_string(index=False))


if __name__ == '__main__':
    main()
