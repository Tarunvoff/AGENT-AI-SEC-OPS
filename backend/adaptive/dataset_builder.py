"""
Dataset Builder
Build training datasets from feedback and original data.
"""
from __future__ import annotations

import json
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


class DatasetBuilder:
    """
    Build fusion training datasets from feedback.
    
    Merges:
    - Original training data
    - User feedback (corrected labels)
    - Focuses on mislabeled examples
    """
    
    def __init__(
        self,
        original_dataset_path: str = "data/fusion_dataset.json",
        output_path: str = "data/fusion_dataset_retrain.json"
    ):
        """
        Initialize dataset builder.
        
        Args:
            original_dataset_path: Path to original fusion dataset
            output_path: Path to save merged dataset
        """
        self.original_dataset_path = original_dataset_path
        self.output_path = output_path
    
    def build_dataset(
        self,
        feedback_records: List[Dict[str, Any]],
        include_original: bool = True
    ) -> Dict[str, Any]:
        """
        Build training dataset.
        
        Args:
            feedback_records: List of feedback records
            include_original: Whether to include original training data
        
        Returns:
            Dataset dictionary
        """
        # Load original dataset
        original_data = []
        if include_original and Path(self.original_dataset_path).exists():
            try:
                with open(self.original_dataset_path, 'r') as f:
                    original_json = json.load(f)
                    original_data = original_json.get('samples', [])
                logger.info(f"Loaded {len(original_data)} original samples")
            except Exception as e:
                logger.error(f"Failed to load original dataset: {e}")
        
        # Convert feedback to training samples
        feedback_samples = []
        for record in feedback_records:
            feature_vector = record.get('feature_vector', [])
            true_label = record.get('true_label', 'benign')
            
            if feature_vector and len(feature_vector) == 6:
                sample = {
                    "features": feature_vector,
                    "label": 1 if true_label == 'malicious' else 0,
                    "source": "feedback",
                    "prompt": record.get('prompt', ''),
                    "session_id": record.get('session_id', ''),
                    "timestamp": record.get('timestamp', '')
                }
                feedback_samples.append(sample)
        
        logger.info(f"Converted {len(feedback_samples)} feedback records to samples")
        
        # Merge datasets
        all_samples = original_data + feedback_samples
        
        # Shuffle
        indices = np.random.permutation(len(all_samples))
        all_samples = [all_samples[i] for i in indices]
        
        dataset = {
            "samples": all_samples,
            "total_count": len(all_samples),
            "original_count": len(original_data),
            "feedback_count": len(feedback_samples),
            "created_at": str(np.datetime64('now'))
        }
        
        # Save dataset
        Path(self.output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, 'w') as f:
            json.dump(dataset, f, indent=2)
        
        logger.info(f"Saved merged dataset: {self.output_path}")
        logger.info(f"  Original: {len(original_data)}, Feedback: {len(feedback_samples)}, Total: {len(all_samples)}")
        
        return dataset
    
    def build_from_mislabeled(
        self,
        mislabeled_records: List[Dict[str, Any]],
        include_original: bool = True,
        oversample_errors: int = 1
    ) -> Dict[str, Any]:
        """
        Build dataset focusing on mislabeled examples.
        
        Args:
            mislabeled_records: List of mislabeled feedback
            include_original: Include original data
            oversample_errors: Number of times to duplicate error samples
        
        Returns:
            Dataset dictionary
        """
        # Duplicate mislabeled samples for emphasis
        expanded_records = []
        for record in mislabeled_records:
            for _ in range(oversample_errors):
                expanded_records.append(record)
        
        logger.info(f"Oversampled {len(mislabeled_records)} errors to {len(expanded_records)} samples")
        
        return self.build_dataset(expanded_records, include_original)
    
    def get_dataset_stats(self, dataset_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Get dataset statistics.
        
        Args:
            dataset_path: Path to dataset (None = use output_path)
        
        Returns:
            Statistics dictionary
        """
        dataset_path = dataset_path or self.output_path
        
        if not Path(dataset_path).exists():
            return {"error": "Dataset not found"}
        
        try:
            with open(dataset_path, 'r') as f:
                data = json.load(f)
            
            samples = data.get('samples', [])
            
            if not samples:
                return {"error": "No samples in dataset"}
            
            labels = [s.get('label', 0) for s in samples]
            positive_count = sum(labels)
            negative_count = len(labels) - positive_count
            
            sources = [s.get('source', 'original') for s in samples]
            source_counts = {}
            for source in set(sources):
                source_counts[source] = sources.count(source)
            
            return {
                "total_samples": len(samples),
                "positive_samples": positive_count,
                "negative_samples": negative_count,
                "positive_ratio": round(positive_count / len(labels), 3) if labels else 0,
                "source_distribution": source_counts,
                "created_at": data.get('created_at', 'unknown')
            }
        
        except Exception as e:
            logger.error(f"Failed to get dataset stats: {e}")
            return {"error": str(e)}
