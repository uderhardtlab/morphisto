import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import torch.nn.functional as F

try:
    from .conditional_autoencoder import ConditionalVoxel3DAutoencoder
except ImportError:
    from conditional_autoencoder import ConditionalVoxel3DAutoencoder


class DiffusionInspiredClassifier:
    """
    Generative discrimination classifier inspired by CytoDiffusion.

    Classifies cells by testing reconstruction error across all classes.
    The class with lowest reconstruction error is predicted.

    Key features:
    - Reconstruction-based classification
    - Confidence scoring via logit margins
    - Batch processing for efficiency
    - Optional Monte Carlo dropout
    """

    def __init__(
        self,
        model: ConditionalVoxel3DAutoencoder,
        class_mapping: Dict[int, str],
        device: str = 'cuda'
    ):
        """
        Initialize classifier.

        Parameters:
        - model: Trained conditional autoencoder
        - class_mapping: Dict mapping class_id to class_name
        - device: 'cuda' or 'cpu'
        """
        self.model = model.to(device)
        self.model.eval()
        self.class_mapping = class_mapping
        self.n_classes = len(class_mapping)
        self.device = device

    def classify_single(
        self,
        mask: np.ndarray,
        return_all_scores: bool = False
    ) -> Dict:
        """
        Classify a single cell mask.

        Parameters:
        - mask: 3D binary mask (D, H, W)
        - return_all_scores: If True, return scores for all classes

        Returns:
        - result: Dict with predicted_class, confidence, and optionally all_scores
        """
        mask_tensor = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0).to(self.device)

        reconstruction_errors = {}

        with torch.no_grad():
            for class_id in range(self.n_classes):
                error = self.model.compute_reconstruction_error(mask_tensor, class_id, reduction='mean')
                reconstruction_errors[class_id] = error.item()

        sorted_classes = sorted(reconstruction_errors.items(), key=lambda x: x[1])
        predicted_class_id = sorted_classes[0][0]
        predicted_class_name = self.class_mapping[predicted_class_id]

        top1_error = sorted_classes[0][1]
        top2_error = sorted_classes[1][1] if len(sorted_classes) > 1 else top1_error

        logit_margin = top2_error - top1_error
        confidence = 1.0 / (1.0 + np.exp(-logit_margin))

        result = {
            'predicted_class_id': predicted_class_id,
            'predicted_class_name': predicted_class_name,
            'confidence': confidence,
            'logit_margin': logit_margin,
            'reconstruction_error': top1_error
        }

        if return_all_scores:
            result['all_scores'] = {
                self.class_mapping[cid]: error
                for cid, error in reconstruction_errors.items()
            }

        return result

    def classify_batch(
        self,
        masks: List[np.ndarray],
        batch_size: int = 8,
        verbose: bool = True
    ) -> List[Dict]:
        """
        Classify multiple cells efficiently.

        Parameters:
        - masks: List of 3D masks
        - batch_size: Batch size for processing
        - verbose: Show progress

        Returns:
        - results: List of classification results
        """
        results = []
        n_cells = len(masks)

        for i in range(0, n_cells, batch_size):
            batch_masks = masks[i:i+batch_size]
            current_batch_size = len(batch_masks)

            mask_tensor = torch.stack([
                torch.from_numpy(m).float().unsqueeze(0)
                for m in batch_masks
            ]).to(self.device)

            reconstruction_errors = np.zeros((current_batch_size, self.n_classes))

            with torch.no_grad():
                for class_id in range(self.n_classes):
                    errors = self.model.compute_reconstruction_error(
                        mask_tensor,
                        class_id,
                        reduction='mean'
                    )
                    reconstruction_errors[:, class_id] = errors.cpu().numpy()

            for j in range(current_batch_size):
                errors = reconstruction_errors[j]
                sorted_indices = np.argsort(errors)

                predicted_class_id = sorted_indices[0]
                predicted_class_name = self.class_mapping[predicted_class_id]

                top1_error = errors[sorted_indices[0]]
                top2_error = errors[sorted_indices[1]] if len(sorted_indices) > 1 else top1_error

                logit_margin = top2_error - top1_error
                confidence = 1.0 / (1.0 + np.exp(-logit_margin))

                results.append({
                    'predicted_class_id': predicted_class_id,
                    'predicted_class_name': predicted_class_name,
                    'confidence': confidence,
                    'logit_margin': logit_margin,
                    'reconstruction_error': top1_error
                })

            if verbose and (i // batch_size) % 10 == 0:
                print(f"Classified {min(i + batch_size, n_cells)}/{n_cells} cells")

        return results

    def classify_with_uncertainty(
        self,
        mask: np.ndarray,
        n_samples: int = 10,
        dropout_rate: float = 0.1
    ) -> Dict:
        """
        Classify with Monte Carlo dropout for uncertainty estimation.

        Parameters:
        - mask: 3D binary mask
        - n_samples: Number of MC samples
        - dropout_rate: Dropout probability

        Returns:
        - result: Classification with uncertainty estimates
        """
        self.model.train()

        mask_tensor = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0).to(self.device)

        predictions = []
        all_errors = []

        for _ in range(n_samples):
            reconstruction_errors = {}

            with torch.no_grad():
                for class_id in range(self.n_classes):
                    error = self.model.compute_reconstruction_error(mask_tensor, class_id, reduction='mean')
                    reconstruction_errors[class_id] = error.item()

            sorted_classes = sorted(reconstruction_errors.items(), key=lambda x: x[1])
            predictions.append(sorted_classes[0][0])
            all_errors.append(list(reconstruction_errors.values()))

        self.model.eval()

        predictions = np.array(predictions)
        all_errors = np.array(all_errors)

        predicted_class_id = int(np.median(predictions))
        predicted_class_name = self.class_mapping[predicted_class_id]

        prediction_entropy = -np.sum(
            np.bincount(predictions) / len(predictions) *
            np.log(np.bincount(predictions) / len(predictions) + 1e-10)
        )

        error_std = np.std(all_errors[:, predicted_class_id])

        epistemic_uncertainty = prediction_entropy
        aleatoric_uncertainty = error_std

        return {
            'predicted_class_id': predicted_class_id,
            'predicted_class_name': predicted_class_name,
            'epistemic_uncertainty': epistemic_uncertainty,
            'aleatoric_uncertainty': aleatoric_uncertainty,
            'prediction_variance': np.var(predictions),
            'mean_reconstruction_error': np.mean(all_errors[:, predicted_class_id])
        }

    def compute_confusion_matrix(
        self,
        masks: List[np.ndarray],
        true_labels: np.ndarray,
        batch_size: int = 8
    ) -> Tuple[np.ndarray, Dict]:
        """
        Compute confusion matrix and accuracy metrics.

        Parameters:
        - masks: List of masks
        - true_labels: True class labels
        - batch_size: Batch size

        Returns:
        - confusion_matrix: (n_classes x n_classes)
        - metrics: Dict with accuracy, precision, recall, F1
        """
        from sklearn.metrics import confusion_matrix, accuracy_score, precision_recall_fscore_support

        results = self.classify_batch(masks, batch_size=batch_size, verbose=False)
        predicted_labels = np.array([r['predicted_class_id'] for r in results])

        # Get all possible labels to avoid sklearn warning with single class
        all_labels = sorted(list(self.class_mapping.keys()))
        cm = confusion_matrix(true_labels, predicted_labels, labels=all_labels)

        accuracy = accuracy_score(true_labels, predicted_labels)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predicted_labels, average='weighted', zero_division=0
        )

        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }

        return cm, metrics

    def save_model(self, path: Path):
        """Save model state."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'class_mapping': self.class_mapping,
            'n_classes': self.n_classes
        }, path)
        print(f"Model saved to {path}")

    @classmethod
    def load_model(
        cls,
        path: Path,
        latent_dim: int = 32,
        input_size: int = 64,
        embedding_dim: int = 64,
        device: str = 'cuda'
    ):
        """
        Load saved model.

        Parameters:
        - path: Path to saved model
        - latent_dim: Latent dimension
        - input_size: Input size
        - embedding_dim: Embedding dimension
        - device: Device

        Returns:
        - classifier: Loaded classifier instance
        """
        checkpoint = torch.load(path, map_location=device)

        model = ConditionalVoxel3DAutoencoder(
            latent_dim=latent_dim,
            input_size=input_size,
            n_classes=checkpoint['n_classes'],
            embedding_dim=embedding_dim
        )
        model.load_state_dict(checkpoint['model_state_dict'])

        classifier = cls(
            model=model,
            class_mapping=checkpoint['class_mapping'],
            device=device
        )

        print(f"Model loaded from {path}")
        return classifier
