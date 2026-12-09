import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import json


class LabelGenerator:
    """
    Tool for generating and managing cell classification labels.

    Supports multiple label sources:
    - Clustering results
    - Metadata columns
    - Manual annotations
    - Saved label files
    """

    def __init__(self):
        self.labels = None
        self.label_names = None
        self.class_mapping = None
        self.train_indices = None
        self.val_indices = None
        self.test_indices = None

    def from_clustering(
        self,
        cluster_labels: np.ndarray,
        label_ids: np.ndarray,
        class_names: Optional[Dict[int, str]] = None
    ) -> Tuple[np.ndarray, Dict[int, str]]:
        """
        Generate labels from clustering results.

        Parameters:
        - cluster_labels: Cluster assignments for each cell
        - label_ids: Cell IDs corresponding to cluster labels
        - class_names: Optional mapping {cluster_id: class_name}

        Returns:
        - labels: Array of class IDs
        - class_mapping: Dict mapping class_id to class_name
        """
        unique_clusters = np.unique(cluster_labels)
        n_classes = len(unique_clusters)

        if class_names is None:
            class_names = {i: f"Cluster_{i}" for i in unique_clusters}

        self.labels = cluster_labels.copy()
        self.label_names = label_ids.copy()
        self.class_mapping = class_names

        print(f"Generated labels from clustering:")
        print(f"  Number of classes: {n_classes}")
        print(f"  Class distribution:")
        for cluster_id in unique_clusters:
            count = np.sum(cluster_labels == cluster_id)
            pct = 100 * count / len(cluster_labels)
            name = class_names.get(cluster_id, f"Cluster_{cluster_id}")
            print(f"    {name}: {count} cells ({pct:.1f}%)")

        return self.labels, self.class_mapping

    def from_metadata(
        self,
        metadata: pd.DataFrame,
        label_ids: np.ndarray,
        column_name: str,
        class_mapping: Optional[Dict[str, int]] = None
    ) -> Tuple[np.ndarray, Dict[int, str]]:
        """
        Generate labels from metadata column.

        Parameters:
        - metadata: DataFrame with cell metadata
        - label_ids: Cell IDs to extract labels for
        - column_name: Name of column containing class labels
        - class_mapping: Optional mapping {class_name: class_id}

        Returns:
        - labels: Array of class IDs
        - class_mapping: Dict mapping class_id to class_name
        """
        if column_name not in metadata.columns:
            raise ValueError(f"Column '{column_name}' not found in metadata")

        merged = metadata.merge(
            pd.DataFrame({'label_id': label_ids}),
            on='label_id',
            how='right'
        )

        if merged['label_id'].isna().any():
            raise ValueError("Some label_ids not found in metadata")

        class_names_raw = merged[column_name].values

        unique_classes = pd.unique(class_names_raw)

        if class_mapping is None:
            class_mapping_forward = {name: i for i, name in enumerate(unique_classes)}
        else:
            class_mapping_forward = class_mapping

        labels = np.array([class_mapping_forward[name] for name in class_names_raw])

        class_mapping_reverse = {v: k for k, v in class_mapping_forward.items()}

        self.labels = labels
        self.label_names = label_ids.copy()
        self.class_mapping = class_mapping_reverse

        print(f"Generated labels from metadata column '{column_name}':")
        print(f"  Number of classes: {len(unique_classes)}")
        print(f"  Class distribution:")
        for class_id, class_name in sorted(class_mapping_reverse.items()):
            count = np.sum(labels == class_id)
            pct = 100 * count / len(labels)
            print(f"    {class_name}: {count} cells ({pct:.1f}%)")

        return self.labels, self.class_mapping

    def from_file(
        self,
        filepath: Union[str, Path]
    ) -> Tuple[np.ndarray, Dict[int, str]]:
        """
        Load labels from saved file.

        Expected format (JSON):
        {
            "labels": [0, 1, 1, 2, ...],
            "label_ids": [1, 2, 3, 4, ...],
            "class_mapping": {"0": "Class_A", "1": "Class_B", ...}
        }

        Parameters:
        - filepath: Path to JSON file

        Returns:
        - labels: Array of class IDs
        - class_mapping: Dict mapping class_id to class_name
        """
        filepath = Path(filepath)

        if not filepath.exists():
            raise FileNotFoundError(f"Label file not found: {filepath}")

        with open(filepath, 'r') as f:
            data = json.load(f)

        self.labels = np.array(data['labels'])
        self.label_names = np.array(data['label_ids'])
        self.class_mapping = {int(k): v for k, v in data['class_mapping'].items()}

        print(f"Loaded labels from {filepath}:")
        print(f"  Number of cells: {len(self.labels)}")
        print(f"  Number of classes: {len(self.class_mapping)}")
        print(f"  Class distribution:")
        for class_id, class_name in sorted(self.class_mapping.items()):
            count = np.sum(self.labels == class_id)
            pct = 100 * count / len(self.labels)
            print(f"    {class_name}: {count} cells ({pct:.1f}%)")

        return self.labels, self.class_mapping

    def save_labels(
        self,
        filepath: Union[str, Path],
        include_splits: bool = True
    ):
        """
        Save labels to JSON file.

        Parameters:
        - filepath: Path to save JSON file
        - include_splits: If True, include train/val/test splits
        """
        if self.labels is None:
            raise ValueError("No labels to save. Generate labels first.")

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        data = {
            'labels': self.labels.tolist(),
            'label_ids': self.label_names.tolist(),
            'class_mapping': {str(k): v for k, v in self.class_mapping.items()}
        }

        if include_splits and self.train_indices is not None:
            data['splits'] = {
                'train': self.train_indices.tolist(),
                'val': self.val_indices.tolist(),
                'test': self.test_indices.tolist()
            }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Labels saved to {filepath}")

    def train_val_test_split(
        self,
        train_size: float = 0.7,
        val_size: float = 0.15,
        test_size: float = 0.15,
        stratify: bool = True,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train/validation/test sets.

        Parameters:
        - train_size: Fraction for training
        - val_size: Fraction for validation
        - test_size: Fraction for testing
        - stratify: If True, maintain class distribution in splits
        - random_state: Random seed for reproducibility

        Returns:
        - train_indices: Indices for training set
        - val_indices: Indices for validation set
        - test_indices: Indices for test set
        """
        if self.labels is None:
            raise ValueError("No labels available. Generate labels first.")

        if not np.isclose(train_size + val_size + test_size, 1.0):
            raise ValueError("Split sizes must sum to 1.0")

        from sklearn.model_selection import train_test_split

        n_samples = len(self.labels)
        indices = np.arange(n_samples)

        if stratify:
            stratify_labels = self.labels
        else:
            stratify_labels = None

        train_val_indices, test_indices = train_test_split(
            indices,
            test_size=test_size,
            stratify=stratify_labels,
            random_state=random_state
        )

        if stratify:
            stratify_labels_train_val = self.labels[train_val_indices]
        else:
            stratify_labels_train_val = None

        val_size_adjusted = val_size / (train_size + val_size)
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=val_size_adjusted,
            stratify=stratify_labels_train_val,
            random_state=random_state
        )

        self.train_indices = train_indices
        self.val_indices = val_indices
        self.test_indices = test_indices

        print(f"\nDataset split:")
        print(f"  Train: {len(train_indices)} cells ({100*len(train_indices)/n_samples:.1f}%)")
        print(f"  Val:   {len(val_indices)} cells ({100*len(val_indices)/n_samples:.1f}%)")
        print(f"  Test:  {len(test_indices)} cells ({100*len(test_indices)/n_samples:.1f}%)")

        if stratify:
            print(f"\n  Class distribution per split:")
            for class_id, class_name in sorted(self.class_mapping.items()):
                train_count = np.sum(self.labels[train_indices] == class_id)
                val_count = np.sum(self.labels[val_indices] == class_id)
                test_count = np.sum(self.labels[test_indices] == class_id)
                print(f"    {class_name}: Train={train_count}, Val={val_count}, Test={test_count}")

        return train_indices, val_indices, test_indices

    def validate_labels(self) -> bool:
        """
        Validate label consistency and completeness.

        Returns:
        - valid: True if labels are valid
        """
        if self.labels is None:
            print("ERROR: No labels generated")
            return False

        if self.label_names is None:
            print("ERROR: No label IDs")
            return False

        if len(self.labels) != len(self.label_names):
            print(f"ERROR: Mismatch between labels ({len(self.labels)}) and IDs ({len(self.label_names)})")
            return False

        unique_labels = np.unique(self.labels)
        if self.class_mapping is not None:
            mapped_classes = set(self.class_mapping.keys())
            if set(unique_labels) != mapped_classes:
                print(f"WARNING: Label classes {set(unique_labels)} don't match mapping {mapped_classes}")
                return False

        min_class_size = min([np.sum(self.labels == c) for c in unique_labels])
        if min_class_size < 3:
            print(f"WARNING: Smallest class has only {min_class_size} samples (recommend >=3 for splitting)")

        print("Label validation passed")
        return True

    def get_statistics(self) -> Dict:
        """
        Get label statistics.

        Returns:
        - stats: Dict with label statistics
        """
        if self.labels is None:
            raise ValueError("No labels available")

        unique_labels = np.unique(self.labels)

        stats = {
            'n_samples': len(self.labels),
            'n_classes': len(unique_labels),
            'class_counts': {},
            'class_percentages': {},
            'imbalance_ratio': None
        }

        for class_id in unique_labels:
            count = np.sum(self.labels == class_id)
            pct = 100 * count / len(self.labels)
            class_name = self.class_mapping.get(class_id, f"Class_{class_id}")
            stats['class_counts'][class_name] = int(count)
            stats['class_percentages'][class_name] = float(pct)

        counts = list(stats['class_counts'].values())
        stats['imbalance_ratio'] = max(counts) / min(counts)

        return stats
