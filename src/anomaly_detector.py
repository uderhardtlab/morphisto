import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats
import matplotlib.pyplot as plt


class AnomalyDetector:
    """
    Reconstruction-based anomaly detection for cell morphology.

    Detects outliers by analyzing reconstruction error across all classes.
    High reconstruction error for all classes indicates anomaly.
    """

    def __init__(self):
        self.threshold = None
        self.training_scores = None
        self.threshold_percentile = 95

    def fit_threshold(
        self,
        reconstruction_errors: np.ndarray,
        method: str = 'percentile',
        percentile: float = 95,
        n_std: float = 3.0
    ):
        """
        Fit anomaly threshold from training data.

        Parameters:
        - reconstruction_errors: Min reconstruction error per sample
        - method: 'percentile', 'std', or 'iqr'
        - percentile: Percentile for threshold (if method='percentile')
        - n_std: Number of standard deviations (if method='std')
        """
        self.training_scores = reconstruction_errors

        if method == 'percentile':
            self.threshold = np.percentile(reconstruction_errors, percentile)
            self.threshold_percentile = percentile
        elif method == 'std':
            mean = np.mean(reconstruction_errors)
            std = np.std(reconstruction_errors)
            self.threshold = mean + n_std * std
        elif method == 'iqr':
            q1 = np.percentile(reconstruction_errors, 25)
            q3 = np.percentile(reconstruction_errors, 75)
            iqr = q3 - q1
            self.threshold = q3 + 1.5 * iqr
        else:
            raise ValueError(f"Unknown method: {method}")

        print(f"Anomaly threshold set to {self.threshold:.6f} (method: {method})")

    def compute_anomaly_score(
        self,
        all_class_errors: np.ndarray
    ) -> float:
        """
        Compute anomaly score from reconstruction errors.

        Parameters:
        - all_class_errors: Reconstruction error for each class (n_classes,)

        Returns:
        - anomaly_score: Lower is more normal, higher is more anomalous
        """
        min_error = np.min(all_class_errors)

        return min_error

    def detect_anomalies(
        self,
        anomaly_scores: np.ndarray,
        threshold: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies based on threshold.

        Parameters:
        - anomaly_scores: Anomaly score per sample
        - threshold: Custom threshold (uses fitted if None)

        Returns:
        - is_anomaly: Boolean array
        - anomaly_indices: Indices of anomalous samples
        """
        if threshold is None:
            if self.threshold is None:
                raise ValueError("No threshold set. Run fit_threshold() first.")
            threshold = self.threshold

        is_anomaly = anomaly_scores > threshold
        anomaly_indices = np.where(is_anomaly)[0]

        return is_anomaly, anomaly_indices

    def compute_anomaly_scores_from_predictions(
        self,
        predictions: List[Dict]
    ) -> np.ndarray:
        """
        Extract anomaly scores from classification predictions.

        Parameters:
        - predictions: List of prediction dicts with 'reconstruction_error'

        Returns:
        - anomaly_scores: Array of anomaly scores
        """
        anomaly_scores = np.array([p['reconstruction_error'] for p in predictions])
        return anomaly_scores

    def get_anomaly_statistics(
        self,
        anomaly_scores: np.ndarray,
        is_anomaly: np.ndarray
    ) -> Dict:
        """
        Compute statistics about detected anomalies.

        Parameters:
        - anomaly_scores: All anomaly scores
        - is_anomaly: Boolean array of anomaly flags

        Returns:
        - stats: Dict with anomaly statistics
        """
        n_total = len(anomaly_scores)
        n_anomalies = is_anomaly.sum()

        stats = {
            'n_total': n_total,
            'n_anomalies': int(n_anomalies),
            'anomaly_rate': n_anomalies / n_total,
            'threshold': self.threshold,
            'mean_score_normal': anomaly_scores[~is_anomaly].mean() if (~is_anomaly).any() else 0.0,
            'std_score_normal': anomaly_scores[~is_anomaly].std() if (~is_anomaly).any() else 0.0,
            'mean_score_anomaly': anomaly_scores[is_anomaly].mean() if is_anomaly.any() else 0.0,
            'std_score_anomaly': anomaly_scores[is_anomaly].std() if is_anomaly.any() else 0.0,
            'min_score': anomaly_scores.min(),
            'max_score': anomaly_scores.max()
        }

        return stats

    def plot_anomaly_distribution(
        self,
        anomaly_scores: np.ndarray,
        is_anomaly: Optional[np.ndarray] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot anomaly score distribution.

        Parameters:
        - anomaly_scores: Anomaly scores
        - is_anomaly: Optional anomaly flags for coloring
        - save_path: Path to save plot
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        if is_anomaly is not None:
            ax1.hist(anomaly_scores[~is_anomaly], bins=30, alpha=0.7,
                    label='Normal', color='blue', edgecolor='black')
            ax1.hist(anomaly_scores[is_anomaly], bins=30, alpha=0.7,
                    label='Anomaly', color='red', edgecolor='black')
        else:
            ax1.hist(anomaly_scores, bins=30, alpha=0.7, edgecolor='black')

        if self.threshold is not None:
            ax1.axvline(self.threshold, color='red', linestyle='--',
                       linewidth=2, label=f'Threshold ({self.threshold:.4f})')

        ax1.set_xlabel('Anomaly Score (Reconstruction Error)', fontsize=12)
        ax1.set_ylabel('Count', fontsize=12)
        ax1.set_title('Anomaly Score Distribution', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        sorted_scores = np.sort(anomaly_scores)
        cumulative = np.arange(1, len(sorted_scores) + 1) / len(sorted_scores)
        ax2.plot(sorted_scores, cumulative, linewidth=2)

        if self.threshold is not None:
            threshold_pct = (anomaly_scores <= self.threshold).sum() / len(anomaly_scores)
            ax2.axvline(self.threshold, color='red', linestyle='--',
                       linewidth=2, label=f'Threshold ({threshold_pct*100:.1f}%ile)')
            ax2.axhline(threshold_pct, color='red', linestyle=':', alpha=0.5)

        ax2.set_xlabel('Anomaly Score', fontsize=12)
        ax2.set_ylabel('Cumulative Probability', fontsize=12)
        ax2.set_title('Cumulative Distribution', fontsize=14)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Anomaly plot saved to {save_path}")

        plt.show()

    def rank_by_anomaly(
        self,
        anomaly_scores: np.ndarray,
        label_ids: Optional[np.ndarray] = None,
        top_n: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Rank samples by anomaly score.

        Parameters:
        - anomaly_scores: Anomaly scores
        - label_ids: Optional cell IDs
        - top_n: Number of top anomalies to return

        Returns:
        - top_anomalies: List of (index/label_id, score) tuples
        """
        sorted_indices = np.argsort(anomaly_scores)[::-1]

        top_anomalies = []
        for i in range(min(top_n, len(sorted_indices))):
            idx = sorted_indices[i]
            score = anomaly_scores[idx]
            if label_ids is not None:
                top_anomalies.append((int(label_ids[idx]), float(score)))
            else:
                top_anomalies.append((int(idx), float(score)))

        return top_anomalies

    def compute_per_class_anomaly_scores(
        self,
        all_errors: np.ndarray
    ) -> np.ndarray:
        """
        Compute per-class anomaly scores.

        Parameters:
        - all_errors: Reconstruction errors (n_samples x n_classes)

        Returns:
        - per_class_scores: Anomaly score for each class (n_samples x n_classes)
        """
        per_class_mean = np.mean(all_errors, axis=0)
        per_class_std = np.std(all_errors, axis=0)

        per_class_scores = (all_errors - per_class_mean) / (per_class_std + 1e-10)

        return per_class_scores

    def detect_novel_class(
        self,
        anomaly_score: float,
        confidence: float,
        anomaly_threshold: float,
        confidence_threshold: float = 0.6
    ) -> bool:
        """
        Detect if sample might be from novel/unknown class.

        Parameters:
        - anomaly_score: Reconstruction error
        - confidence: Classification confidence
        - anomaly_threshold: Threshold for anomaly
        - confidence_threshold: Threshold for low confidence

        Returns:
        - is_novel: True if likely novel class
        """
        is_anomalous = anomaly_score > anomaly_threshold
        is_uncertain = confidence < confidence_threshold

        is_novel = is_anomalous and is_uncertain

        return is_novel

    def save_threshold(self, path: str):
        """Save fitted threshold and training scores."""
        np.savez(
            path,
            threshold=self.threshold,
            training_scores=self.training_scores,
            threshold_percentile=self.threshold_percentile
        )
        print(f"Anomaly detector parameters saved to {path}")

    def load_threshold(self, path: str):
        """Load fitted threshold and training scores."""
        data = np.load(path)
        self.threshold = float(data['threshold'])
        self.training_scores = data['training_scores']
        self.threshold_percentile = float(data['threshold_percentile'])
        print(f"Anomaly detector parameters loaded from {path}")
        print(f"  Threshold: {self.threshold:.6f}")
        print(f"  Percentile: {self.threshold_percentile:.1f}")
