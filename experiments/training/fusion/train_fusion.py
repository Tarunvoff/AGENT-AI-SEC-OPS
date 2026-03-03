"""
Learned Fusion Engine Training Pipeline
Production-grade training with early stopping, mixed precision, and comprehensive logging.
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
import sys
from pathlib import Path

# File lives at experiments/training/fusion/ — go up 4 levels to project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from fusion_engine.model import FusionMLP


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FusionDataset(Dataset):
    """Dataset for fusion model training."""
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        Initialize dataset.
        
        Args:
            features: Feature array of shape (n_samples, 6)
            labels: Label array of shape (n_samples,)
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    
    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Validation loss
        
        Returns:
            True if training should stop, False otherwise
        """
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            logger.info(f"EarlyStopping counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        
        return self.early_stop


def load_dataset(data_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load fusion dataset from JSON.
    
    Args:
        data_path: Path to fusion_dataset.json
    
    Returns:
        features: Feature array of shape (n_samples, 6)
        labels: Label array of shape (n_samples,)
    """
    logger.info(f"Loading dataset from {data_path}")
    
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    features = []
    labels = []
    
    feature_names = [
        'anomaly_score',
        'if_score',
        'pattern_score',
        'max_similarity_score',
        'trajectory_score',
        'intent_entropy'
    ]
    
    for entry in data:
        feature_vector = [entry[name] for name in feature_names]
        features.append(feature_vector)
        labels.append(entry['label'])
    
    features = np.array(features, dtype=np.float32)
    labels = np.array(labels, dtype=np.float32)
    
    logger.info(f"Loaded {len(features)} samples")
    logger.info(f"Feature shape: {features.shape}")
    logger.info(f"Label distribution: {np.bincount(labels.astype(int))}")
    
    return features, labels


def create_dataloaders(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 256,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        features: Feature array
        labels: Label array
        batch_size: Batch size
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        seed: Random seed
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # Create dataset
    dataset = FusionDataset(features, labels)
    
    # Calculate split sizes
    n_samples = len(dataset)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    n_test = n_samples - n_train - n_val
    
    logger.info(f"Split sizes - Train: {n_train}, Val: {n_val}, Test: {n_test}")
    
    # Split dataset
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [n_train, n_val, n_test], generator=generator
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )
    
    return train_loader, val_loader, test_loader


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: GradScaler,
    max_grad_norm: float = 1.0
) -> float:
    """
    Train for one epoch.
    
    Args:
        model: Model to train
        train_loader: Training dataloader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        scaler: Gradient scaler for mixed precision
        max_grad_norm: Maximum gradient norm for clipping
    
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for features, labels in train_loader:
        features = features.to(device)
        labels = labels.to(device).unsqueeze(1)
        
        optimizer.zero_grad()
        
        # Mixed precision training
        with autocast():
            logits = model(features)
            loss = criterion(logits, labels)
        
        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        
        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        
        # Optimizer step
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / n_batches


def validate_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """
    Validate for one epoch.
    
    Args:
        model: Model to validate
        val_loader: Validation dataloader
        criterion: Loss function
        device: Device to validate on
    
    Returns:
        Average validation loss
    """
    model.eval()
    total_loss = 0.0
    n_batches = 0
    
    with torch.no_grad():
        for features, labels in val_loader:
            features = features.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            logits = model(features)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            n_batches += 1
    
    return total_loss / n_batches


def train_fusion_model(
    data_path: str,
    output_dir: str,
    batch_size: int = 256,
    epochs: int = 30,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 5,
    seed: int = 42
) -> Dict:
    """
    Train fusion model with full pipeline.
    
    Args:
        data_path: Path to fusion_dataset.json
        output_dir: Directory to save outputs
        batch_size: Batch size
        epochs: Number of epochs
        learning_rate: Learning rate
        weight_decay: Weight decay
        early_stopping_patience: Early stopping patience
        seed: Random seed
    
    Returns:
        Training history dictionary
    """
    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    if device.type == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load dataset
    features, labels = load_dataset(data_path)
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        features, labels, batch_size=batch_size, seed=seed
    )
    
    # Initialize model
    model = FusionMLP().to(device)
    logger.info(f"Model parameters: {model.get_num_parameters():,}")
    
    # Loss function
    criterion = nn.BCEWithLogitsLoss()
    
    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    # Scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Mixed precision scaler
    scaler = GradScaler()
    
    # Early stopping
    early_stopping = EarlyStopping(patience=early_stopping_patience)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'learning_rate': []
    }
    
    best_val_loss = float('inf')
    best_model_state = None
    
    # Training loop
    logger.info("=" * 80)
    logger.info("Starting training")
    logger.info("=" * 80)
    
    start_time = time.time()
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        
        # Train
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        
        # Validate
        val_loss = validate_epoch(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step()
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
        
        epoch_time = time.time() - epoch_start_time
        
        # Log progress
        logger.info(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f} | "
            f"Time: {epoch_time:.2f}s"
        )
        
        # Early stopping check
        if early_stopping(val_loss):
            logger.info(f"Early stopping triggered at epoch {epoch + 1}")
            break
    
    total_time = time.time() - start_time
    logger.info("=" * 80)
    logger.info(f"Training completed in {total_time:.2f}s")
    logger.info("=" * 80)
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    # Save model
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    model_path = output_path / 'fusion_model.pt'
    torch.save({
        'model_state_dict': best_model_state,
        'model_config': {
            'input_size': 6,
            'hidden_sizes': [64, 32],
            'output_size': 1
        },
        'training_config': {
            'batch_size': batch_size,
            'epochs': epochs,
            'learning_rate': learning_rate,
            'weight_decay': weight_decay,
            'seed': seed
        },
        'history': history
    }, model_path)
    
    logger.info(f"Model saved to {model_path}")
    
    # Save training history
    history_path = output_path / 'fusion_training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    logger.info(f"Training history saved to {history_path}")
    
    return history


def main():
    """Main training function."""
    # Paths
    data_path = 'data/fusion_dataset.json'
    output_dir = 'models'
    
    # Train model
    history = train_fusion_model(
        data_path=data_path,
        output_dir=output_dir,
        batch_size=256,
        epochs=30,
        learning_rate=1e-3,
        weight_decay=1e-4,
        early_stopping_patience=5,
        seed=42
    )
    
    logger.info("Training pipeline completed successfully")


if __name__ == '__main__':
    main()
