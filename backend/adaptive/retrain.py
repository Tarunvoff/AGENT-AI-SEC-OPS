"""
Retrain Engine
Retrain fusion model with updated dataset.
"""
from __future__ import annotations

import json
import logging
from typing import Dict, Any, Optional
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

logger = logging.getLogger(__name__)


class FusionDataset(Dataset):
    """PyTorch dataset for fusion model."""
    
    def __init__(self, samples: list):
        """
        Initialize dataset.
        
        Args:
            samples: List of sample dictionaries with 'features' and 'label'
        """
        self.features = []
        self.labels = []
        
        for sample in samples:
            features = sample.get('features', [])
            label = sample.get('label', 0)
            
            if features and len(features) == 6:
                self.features.append(features)
                self.labels.append(label)
        
        self.features = torch.tensor(self.features, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.float32)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class RetrainEngine:
    """
    Retrain fusion model and compute optimal threshold.
    """
    
    def __init__(
        self,
        model_class,
        database,
        device: Optional[str] = None
    ):
        """
        Initialize retrain engine.
        
        Args:
            model_class: FusionMLP class
            database: Database instance
            device: Torch device
        """
        self.model_class = model_class
        self.database = database
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        logger.info(f"RetrainEngine initialized on {self.device}")
    
    def train(
        self,
        dataset_path: str,
        epochs: int = 50,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        validation_split: float = 0.2
    ) -> Dict[str, Any]:
        """
        Train fusion model.
        
        Args:
            dataset_path: Path to training dataset JSON
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            validation_split: Validation split ratio
        
        Returns:
            Training results
        """
        logger.info(f"Starting retraining from {dataset_path}")
        
        # Load dataset
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
        samples = data.get('samples', [])
        logger.info(f"Loaded {len(samples)} samples")
        
        # Split train/validation
        split_idx = int(len(samples) * (1 - validation_split))
        train_samples = samples[:split_idx]
        val_samples = samples[split_idx:]
        
        train_dataset = FusionDataset(train_samples)
        val_dataset = FusionDataset(val_samples)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        
        # Initialize model
        model = self.model_class().to(self.device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        
        # Training loop
        best_f1 = 0.0
        best_epoch = 0
        history = []
        
        for epoch in range(epochs):
            # Train
            model.train()
            train_loss = 0.0
            
            for features, labels in train_loader:
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(features).squeeze()
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation
            model.eval()
            val_loss = 0.0
            all_preds = []
            all_labels = []
            
            with torch.no_grad():
                for features, labels in val_loader:
                    features = features.to(self.device)
                    labels = labels.to(self.device)
                    
                    outputs = model(features).squeeze()
                    loss = criterion(outputs, labels)
                    val_loss += loss.item()
                    
                    # Sigmoid for probabilities
                    probs = torch.sigmoid(outputs)
                    preds = (probs >= 0.5).float()
                    
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
            
            val_loss /= len(val_loader)
            
            # Metrics
            accuracy = accuracy_score(all_labels, all_preds)
            precision = precision_score(all_labels, all_preds, zero_division=0)
            recall = recall_score(all_labels, all_preds, zero_division=0)
            f1 = f1_score(all_labels, all_preds, zero_division=0)
            
            history.append({
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "accuracy": round(accuracy, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4)
            })
            
            if f1 > best_f1:
                best_f1 = f1
                best_epoch = epoch + 1
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs}: Loss={train_loss:.4f}, F1={f1:.4f}")
        
        logger.info(f"Training completed. Best F1={best_f1:.4f} at epoch {best_epoch}")
        
        return {
            "model": model,
            "history": history,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "final_metrics": history[-1] if history else {}
        }
    
    def compute_optimal_threshold(
        self,
        model: nn.Module,
        dataset_path: str
    ) -> Dict[str, Any]:
        """
        Compute optimal classification threshold (maximize F1).
        
        Args:
            model: Trained model
            dataset_path: Validation dataset path
        
        Returns:
            Threshold and metrics
        """
        logger.info("Computing optimal threshold")
        
        # Load dataset
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
        samples = data.get('samples', [])
        dataset = FusionDataset(samples)
        loader = DataLoader(dataset, batch_size=64, shuffle=False)
        
        # Get predictions
        model.eval()
        all_scores = []
        all_labels = []
        
        with torch.no_grad():
            for features, labels in loader:
                features = features.to(self.device)
                outputs = model(features).squeeze()
                scores = torch.sigmoid(outputs)
                
                all_scores.extend(scores.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        all_scores = np.array(all_scores)
        all_labels = np.array(all_labels)
        
        # Search for optimal threshold
        best_threshold = 0.5
        best_f1 = 0.0
        
        thresholds = np.linspace(0.1, 0.9, 81)
        
        for threshold in thresholds:
            preds = (all_scores >= threshold).astype(int)
            f1 = f1_score(all_labels, preds, zero_division=0)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        # Compute metrics at optimal threshold
        optimal_preds = (all_scores >= best_threshold).astype(int)
        
        accuracy = accuracy_score(all_labels, optimal_preds)
        precision = precision_score(all_labels, optimal_preds, zero_division=0)
        recall = recall_score(all_labels, optimal_preds, zero_division=0)
        
        logger.info(f"Optimal threshold: {best_threshold:.4f} (F1={best_f1:.4f})")
        
        return {
            "optimal_threshold": round(float(best_threshold), 4),
            "accuracy": round(float(accuracy), 4),
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(best_f1), 4)
        }
    
    def save_model_version(
        self,
        model: nn.Module,
        threshold: float,
        performance_metrics: Dict[str, Any],
        training_samples: int
    ) -> int:
        """
        Save model version.
        
        Args:
            model: Trained model
            threshold: Optimal threshold
            performance_metrics: Performance metrics
            training_samples: Number of training samples
        
        Returns:
            Version number
        """
        # Get next version number
        versions = self.database.get_all_model_versions()
        next_version = max([v['version'] for v in versions], default=0) + 1
        
        # Save model
        model_path = f"models/fusion_model_v{next_version}.pt"
        threshold_path = f"models/fusion_threshold_v{next_version}.json"
        
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save model state
        torch.save({
            'model_state_dict': model.state_dict(),
            'version': next_version,
            'timestamp': datetime.utcnow().isoformat()
        }, model_path)
        
        # Save threshold
        threshold_data = {
            'optimal_threshold': threshold,
            'version': next_version,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        with open(threshold_path, 'w') as f:
            json.dump(threshold_data, f, indent=2)
        
        # Record in database
        model_record = {
            'version': next_version,
            'model_path': model_path,
            'threshold_path': threshold_path,
            'performance_metrics': performance_metrics,
            'training_samples': training_samples,
            'active': False  # Not active by default
        }
        
        self.database.insert_model_version(model_record)
        
        logger.info(f"Saved model version {next_version}: {model_path}")
        
        return next_version
    
    def retrain_full_pipeline(
        self,
        dataset_path: str,
        epochs: int = 50,
        activate: bool = False
    ) -> Dict[str, Any]:
        """
        Complete retraining pipeline.
        
        Args:
            dataset_path: Training dataset path
            epochs: Training epochs
            activate: Whether to activate the new model
        
        Returns:
            Results dictionary
        """
        logger.info("=== Starting Full Retraining Pipeline ===")
        
        # Train model
        train_results = self.train(dataset_path, epochs=epochs)
        model = train_results['model']
        
        # Compute optimal threshold
        threshold_results = self.compute_optimal_threshold(model, dataset_path)
        optimal_threshold = threshold_results['optimal_threshold']
        
        # Save model version
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        training_samples = data.get('total_count', 0)
        
        version = self.save_model_version(
            model,
            optimal_threshold,
            threshold_results,
            training_samples
        )
        
        # Optionally activate
        if activate:
            self.database.set_active_model(version)
            logger.info(f"Activated model version {version}")
        
        logger.info("=== Retraining Pipeline Completed ===")
        
        return {
            "version": version,
            "training_samples": training_samples,
            "epochs": epochs,
            "best_f1": train_results['best_f1'],
            "optimal_threshold": optimal_threshold,
            "performance_metrics": threshold_results,
            "activated": activate
        }
