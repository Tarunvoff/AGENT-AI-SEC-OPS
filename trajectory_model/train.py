"""
Training script for Trajectory Transformer model.

Features:
- GPU optimization (RTX 4060)
- Mixed precision training (AMP)
- Gradient clipping
- Early stopping
- Best model checkpointing
- Learning rate scheduling
- Training logs
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from pathlib import Path
from typing import Dict, Optional
import time
import logging
import argparse
import json

from .model import TrajectoryTransformer, create_trajectory_model
from .dataset import (
    TrajectoryDataset,
    collate_trajectory_batch,
    load_trajectory_data,
    create_balanced_split
)
from .utils import (
    EmbeddingGenerator,
    save_model,
    set_seed,
    get_device,
    setup_logging,
    EarlyStopping,
    format_time
)

logger = logging.getLogger(__name__)


class TrajectoryTrainer:
    """
    Trainer class for trajectory model with full optimization suite.
    """
    
    def __init__(
        self,
        model: TrajectoryTransformer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: str = "cuda",
        learning_rate: float = 3e-4,
        epochs: int = 12,
        use_amp: bool = True,
        gradient_clip: float = 1.0,
        early_stopping_patience: int = 5,
        save_dir: Path = Path("models"),
        log_interval: int = 10
    ):
        """
        Args:
            model: TrajectoryTransformer model
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device for training
            learning_rate: Learning rate
            epochs: Number of training epochs
            use_amp: Use automatic mixed precision
            gradient_clip: Gradient clipping threshold
            early_stopping_patience: Patience for early stopping
            save_dir: Directory to save models
            log_interval: Logging interval (batches)
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.use_amp = use_amp and (device == "cuda")
        self.gradient_clip = gradient_clip
        self.log_interval = log_interval
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Loss function
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Optimizer (AdamW)
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.01
        )
        
        # Learning rate scheduler (CosineAnnealingLR)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=epochs,
            eta_min=1e-6
        )
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.use_amp else None
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            mode='max'  # Maximize F1 score
        )
        
        # Training state
        self.best_val_f1 = 0.0
        self.best_epoch = 0
        self.training_history = []
        
        logger.info(f"Trainer initialized:")
        logger.info(f"  Device: {device}")
        logger.info(f"  Mixed Precision: {self.use_amp}")
        logger.info(f"  Learning Rate: {learning_rate}")
        logger.info(f"  Epochs: {epochs}")
        logger.info(f"  Train samples: {len(train_loader.dataset)}")
        logger.info(f"  Val samples: {len(val_loader.dataset)}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        epoch_start = time.time()
        
        for batch_idx, (embeddings, masks, labels) in enumerate(self.train_loader):
            # Move to device
            embeddings = embeddings.to(self.device)
            masks = masks.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    logits, probs = self.model(embeddings, masks)
                    loss = self.criterion(logits, labels)
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, probs = self.model(embeddings, masks)
                loss = self.criterion(logits, labels)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
                
                # Optimizer step
                self.optimizer.step()
            
            # Compute accuracy
            predictions = (probs >= 0.5).long()
            correct = (predictions == labels.long()).sum().item()
            
            # Update metrics
            total_loss += loss.item() * embeddings.size(0)
            total_correct += correct
            total_samples += embeddings.size(0)
            
            # Log progress
            if (batch_idx + 1) % self.log_interval == 0:
                avg_loss = total_loss / total_samples
                avg_acc = total_correct / total_samples
                logger.info(
                    f"Epoch {epoch} [{batch_idx + 1}/{len(self.train_loader)}] "
                    f"Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}"
                )
        
        epoch_time = time.time() - epoch_start
        
        # Compute epoch metrics
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        
        logger.info(
            f"Epoch {epoch} Training Complete - "
            f"Loss: {avg_loss:.4f}, Acc: {avg_acc:.4f}, "
            f"Time: {format_time(epoch_time)}"
        )
        
        return {
            'loss': avg_loss,
            'accuracy': avg_acc,
            'time': epoch_time
        }
    
    def validate(self, epoch: int) -> Dict[str, float]:
        """
        Validate the model.
        
        Args:
            epoch: Current epoch number
        
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for embeddings, masks, labels in self.val_loader:
                # Move to device
                embeddings = embeddings.to(self.device)
                masks = masks.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                if self.use_amp:
                    with autocast():
                        logits, probs = self.model(embeddings, masks)
                        loss = self.criterion(logits, labels)
                else:
                    logits, probs = self.model(embeddings, masks)
                    loss = self.criterion(logits, labels)
                
                # Predictions
                predictions = (probs >= 0.5).long()
                
                # Store results
                total_loss += loss.item() * embeddings.size(0)
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Compute metrics
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels).astype(int)
        all_probs = np.array(all_probs)
        
        avg_loss = total_loss / len(self.val_loader.dataset)
        accuracy = (all_predictions == all_labels).mean()
        
        # Compute precision, recall, F1
        tp = ((all_predictions == 1) & (all_labels == 1)).sum()
        fp = ((all_predictions == 1) & (all_labels == 0)).sum()
        fn = ((all_predictions == 0) & (all_labels == 1)).sum()
        
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        
        logger.info(
            f"Epoch {epoch} Validation - "
            f"Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}, "
            f"P: {precision:.4f}, R: {recall:.4f}, F1: {f1:.4f}"
        )
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    def train(self) -> Dict[str, float]:
        """
        Full training loop.
        
        Returns:
            Best validation metrics
        """
        logger.info("Starting training...")
        training_start = time.time()
        
        for epoch in range(1, self.epochs + 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Epoch {epoch}/{self.epochs}")
            logger.info(f"{'='*60}")
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            # Update learning rate
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            logger.info(f"Learning Rate: {current_lr:.2e}")
            
            # Store history
            self.training_history.append({
                'epoch': epoch,
                'train': train_metrics,
                'val': val_metrics,
                'lr': current_lr
            })
            
            # Check for best model
            val_f1 = val_metrics['f1']
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.best_epoch = epoch
                
                # Save best model
                best_model_path = self.save_dir / "trajectory_model_best.pt"
                save_model(
                    self.model,
                    best_model_path,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metrics=val_metrics
                )
                logger.info(f"✓ New best model saved (F1: {val_f1:.4f})")
            
            # Early stopping check
            if self.early_stopping(val_f1):
                logger.info(f"Early stopping at epoch {epoch}")
                break
        
        training_time = time.time() - training_start
        logger.info(f"\n{'='*60}")
        logger.info(f"Training Complete!")
        logger.info(f"Total Time: {format_time(training_time)}")
        logger.info(f"Best Epoch: {self.best_epoch}")
        logger.info(f"Best Val F1: {self.best_val_f1:.4f}")
        logger.info(f"{'='*60}\n")
        
        # Save final model
        final_model_path = self.save_dir / "trajectory_model_final.pt"
        save_model(self.model, final_model_path)
        
        # Save training history
        history_path = self.save_dir / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        logger.info(f"Training history saved to {history_path}")
        
        return {
            'best_epoch': self.best_epoch,
            'best_val_f1': self.best_val_f1,
            'training_time': training_time
        }


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train Trajectory Transformer Model")
    
    parser.add_argument("--data", type=str, required=True, help="Path to training data JSON")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--epochs", type=int, default=12, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=512, help="Hidden dimension")
    parser.add_argument("--num-layers", type=int, default=3, help="Number of transformer layers")
    parser.add_argument("--num-heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate")
    parser.add_argument("--max-seq-len", type=int, default=10, help="Maximum sequence length")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    parser.add_argument("--gradient-clip", type=float, default=1.0, help="Gradient clipping threshold")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save-dir", type=str, default="models", help="Directory to save models")
    parser.add_argument("--no-cache", action="store_true", help="Disable embedding caching")
    
    args = parser.parse_args()
    
    # Setup
    setup_logging(log_level="INFO")
    set_seed(args.seed)
    device = get_device()
    
    # Load data
    logger.info(f"Loading data from {args.data}")
    data = load_trajectory_data(Path(args.data))
    
    # Split data
    train_data, val_data = create_balanced_split(data, train_ratio=0.8, random_seed=args.seed)
    
    # Create embedding generator
    logger.info("Initializing embedding generator...")
    embedding_generator = EmbeddingGenerator(device=device, batch_size=32)
    
    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = TrajectoryDataset(
        train_data,
        embedding_fn=embedding_generator,
        max_seq_len=args.max_seq_len,
        cache_embeddings=not args.no_cache,
        device=device
    )
    
    val_dataset = TrajectoryDataset(
        val_data,
        embedding_fn=embedding_generator,
        max_seq_len=args.max_seq_len,
        cache_embeddings=not args.no_cache,
        device=device
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_trajectory_batch,
        num_workers=0,  # Set to 0 for Windows compatibility
        pin_memory=True if device == "cuda" else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_trajectory_batch,
        num_workers=0,
        pin_memory=True if device == "cuda" else False
    )
    
    # Create model
    logger.info("Creating model...")
    model = create_trajectory_model(
        input_dim=1024,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        dropout=args.dropout,
        max_seq_len=args.max_seq_len,
        device=device
    )
    
    # Create trainer
    trainer = TrajectoryTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.lr,
        epochs=args.epochs,
        use_amp=not args.no_amp,
        gradient_clip=args.gradient_clip,
        early_stopping_patience=args.patience,
        save_dir=Path(args.save_dir)
    )
    
    # Train
    results = trainer.train()
    
    logger.info("Training completed successfully!")
    logger.info(f"Best model saved to {args.save_dir}/trajectory_model_best.pt")


if __name__ == "__main__":
    main()
