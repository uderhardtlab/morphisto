import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt


class UncertaintyQuantifier:
    """
    Uncertainty quantification for classification predictions.

    Provides metrics for:
    - Aleatoric uncertainty (data noise)
    - Epistemic uncertainty (model uncertainty)
    - Confidence calibration
    - Uncertainty visualization
    """

    def __init__(self):
        self.calibration_temperature = 1.0

    def compute_prediction_entropy(self, class_scores: np.ndarray) -> float:
        """
        Compute entropy of prediction distribution.

        Parameters:
        - class_scores: Array of scores/probabilities for each class

        Returns:
        - entropy: Prediction entropy (higher = more uncertain)
        """
        probs = np.exp(-class_scores)
        probs = probs / probs.sum()
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        return entropy

    def compute_confidence_intervals(
        self,
        predictions: List[Dict],
        confidence_level: float = 0.95
    ) -> Dict:
        """
        Compute confidence intervals for predictions.

        Parameters:
        - predictions: List of prediction dicts with 'confidence'
        - confidence_level: CI level (default 0.95)

        Returns:
        - intervals: Dict with mean, std, lower, upper bounds
        """
        confidences = np.array([p['confidence'] for p in predictions])

        mean_conf = np.mean(confidences)
        std_conf = np.std(confidences)
        sem_conf = stats.sem(confidences)

        z_score = stats.norm.ppf((1 + confidence_level) / 2)
        margin = z_score * sem_conf

        return {
            'mean_confidence': mean_conf,
            'std_confidence': std_conf,
            'lower_bound': mean_conf - margin,
            'upper_bound': mean_conf + margin,
            'confidence_level': confidence_level
        }

    def calibrate_confidence(
        self,
        confidences: np.ndarray,
        accuracies: np.ndarray,
        method: str = 'temperature'
    ) -> float:
        """
        Calibrate confidence scores using temperature scaling.

        Parameters:
        - confidences: Predicted confidence scores
        - accuracies: Binary correctness (1 = correct, 0 = incorrect)
        - method: Calibration method ('temperature' or 'platt')

        Returns:
        - temperature: Optimal temperature parameter
        """
        if method == 'temperature':
            from scipy.optimize import minimize_scalar

            def nll(T):
                calibrated = 1 / (1 + np.exp(-np.log(confidences / (1 - confidences + 1e-10)) / T))
                return -np.sum(accuracies * np.log(calibrated + 1e-10) +
                              (1 - accuracies) * np.log(1 - calibrated + 1e-10))

            result = minimize_scalar(nll, bounds=(0.1, 10.0), method='bounded')
            self.calibration_temperature = result.x
            return self.calibration_temperature

        else:
            raise NotImplementedError(f"Method {method} not implemented")

    def apply_temperature_scaling(
        self,
        confidence: float,
        temperature: Optional[float] = None
    ) -> float:
        """
        Apply temperature scaling to confidence score.

        Parameters:
        - confidence: Raw confidence
        - temperature: Temperature parameter (uses self.calibration_temperature if None)

        Returns:
        - calibrated_confidence: Calibrated confidence
        """
        if temperature is None:
            temperature = self.calibration_temperature

        logit = np.log(confidence / (1 - confidence + 1e-10))
        scaled_logit = logit / temperature
        calibrated = 1 / (1 + np.exp(-scaled_logit))

        return calibrated

    def compute_ece(
        self,
        confidences: np.ndarray,
        accuracies: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """
        Compute Expected Calibration Error (ECE).

        Parameters:
        - confidences: Predicted confidence scores
        - accuracies: Binary correctness
        - n_bins: Number of bins

        Returns:
        - ece: Expected calibration error
        """
        # Ensure inputs are at least 1-dimensional arrays
        confidences = np.atleast_1d(np.asarray(confidences))
        accuracies = np.atleast_1d(np.asarray(accuracies))

        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        ece = 0.0

        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.mean()

            if prop_in_bin > 0:
                accuracy_in_bin = accuracies[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return ece

    def plot_calibration_curve(
        self,
        confidences: np.ndarray,
        accuracies: np.ndarray,
        n_bins: int = 10,
        save_path: Optional[str] = None
    ):
        """
        Plot reliability diagram (calibration curve).

        Parameters:
        - confidences: Predicted confidence scores
        - accuracies: Binary correctness
        - n_bins: Number of bins
        - save_path: Path to save plot
        """
        # Ensure inputs are at least 1-dimensional arrays
        confidences = np.atleast_1d(np.asarray(confidences))
        accuracies = np.atleast_1d(np.asarray(accuracies))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        fraction_of_positives, mean_predicted_value = calibration_curve(
            accuracies, confidences, n_bins=n_bins, strategy='uniform'
        )

        ax1.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
        ax1.plot(mean_predicted_value, fraction_of_positives, 'o-', label='Model')
        ax1.set_xlabel('Mean Predicted Confidence')
        ax1.set_ylabel('Fraction of Positives (Accuracy)')
        ax1.set_title('Calibration Curve')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.hist(confidences, bins=n_bins, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Confidence')
        ax2.set_ylabel('Count')
        ax2.set_title('Confidence Distribution')
        ax2.grid(True, alpha=0.3)

        ece = self.compute_ece(confidences, accuracies, n_bins)
        fig.suptitle(f'Model Calibration (ECE = {ece:.3f})', fontsize=14)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Calibration plot saved to {save_path}")

        plt.show()

    def analyze_uncertainty_by_class(
        self,
        predictions: List[Dict],
        true_labels: np.ndarray,
        class_mapping: Dict[int, str]
    ) -> Dict:
        """
        Analyze uncertainty metrics per class.

        Parameters:
        - predictions: List of prediction dicts
        - true_labels: True class labels
        - class_mapping: Class ID to name mapping

        Returns:
        - class_stats: Dict with per-class uncertainty statistics
        """
        confidences = np.array([p['confidence'] for p in predictions])
        predicted_labels = np.array([p['predicted_class_id'] for p in predictions])
        true_labels = np.atleast_1d(np.asarray(true_labels))

        # Check if true_labels matches predictions length
        if len(true_labels) != len(predicted_labels):
            return {}  # Return empty dict if labels don't match

        correctness = np.atleast_1d(np.asarray(predicted_labels == true_labels)).astype(int)

        class_stats = {}

        for class_id, class_name in class_mapping.items():
            mask = (true_labels == class_id)

            if mask.sum() == 0:
                continue

            class_conf = confidences[mask]
            class_correct = correctness[mask]

            class_stats[class_name] = {
                'n_samples': mask.sum(),
                'mean_confidence': class_conf.mean(),
                'std_confidence': class_conf.std(),
                'accuracy': class_correct.mean(),
                'mean_confidence_correct': class_conf[class_correct == 1].mean() if (class_correct == 1).any() else 0.0,
                'mean_confidence_incorrect': class_conf[class_correct == 0].mean() if (class_correct == 0).any() else 0.0
            }

        return class_stats

    def detect_uncertain_predictions(
        self,
        predictions: List[Dict],
        threshold_percentile: float = 10
    ) -> np.ndarray:
        """
        Detect uncertain predictions based on confidence threshold.

        Parameters:
        - predictions: List of prediction dicts
        - threshold_percentile: Percentile below which predictions are uncertain

        Returns:
        - uncertain_indices: Indices of uncertain predictions
        """
        confidences = np.array([p['confidence'] for p in predictions])
        threshold = np.percentile(confidences, threshold_percentile)

        uncertain_indices = np.where(confidences < threshold)[0]

        return uncertain_indices

    def compute_uncertainty_metrics(
        self,
        predictions: List[Dict],
        true_labels: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Compute comprehensive uncertainty metrics.

        Parameters:
        - predictions: List of prediction dicts
        - true_labels: Optional true labels for calibration metrics

        Returns:
        - metrics: Dict with all uncertainty metrics
        """
        confidences = np.array([p['confidence'] for p in predictions])
        logit_margins = np.array([p['logit_margin'] for p in predictions])

        metrics = {
            'mean_confidence': confidences.mean(),
            'std_confidence': confidences.std(),
            'median_confidence': np.median(confidences),
            'min_confidence': confidences.min(),
            'max_confidence': confidences.max(),
            'mean_logit_margin': logit_margins.mean(),
            'std_logit_margin': logit_margins.std()
        }

        if true_labels is not None:
            predicted_labels = np.array([p['predicted_class_id'] for p in predictions])
            true_labels = np.atleast_1d(np.asarray(true_labels))

            # Only compute accuracy metrics if true_labels matches predictions length
            if len(true_labels) == len(predicted_labels):
                accuracies = np.atleast_1d(np.asarray(predicted_labels == true_labels)).astype(int)

                metrics['accuracy'] = accuracies.mean()
                metrics['ece'] = self.compute_ece(confidences, accuracies)

                confident_mask = confidences > np.median(confidences)

                if np.any(confident_mask):
                    metrics['accuracy_high_confidence'] = accuracies[confident_mask].mean()
                else:
                    metrics['accuracy_high_confidence'] = np.nan

                if np.any(~confident_mask):
                    metrics['accuracy_low_confidence'] = accuracies[~confident_mask].mean()
                else:
                    metrics['accuracy_low_confidence'] = np.nan

        return metrics
