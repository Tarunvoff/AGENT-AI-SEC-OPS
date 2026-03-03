"""
Drift Detection Engine
Detect distribution shifts in fusion scores over time.
"""
from __future__ import annotations

import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
from scipy.stats import wasserstein_distance
from scipy.special import kl_div

logger = logging.getLogger(__name__)


class DriftDetector:
    """
    Detect drift in fusion score distributions.
    
    Methods:
    - KL Divergence
    - Wasserstein Distance
    
    Maintains baseline and compares recent data.
    """
    
    def __init__(
        self,
        database,
        baseline_path: str = "data/baseline_scores.json",
        kl_threshold: float = 0.1,
        wasserstein_threshold: float = 0.15
    ):
        """
        Initialize drift detector.
        
        Args:
            database: Database instance
            baseline_path: Path to baseline scores JSON
            kl_threshold: KL divergence alert threshold
            wasserstein_threshold: Wasserstein distance alert threshold
        """
        self.database = database
        self.baseline_path = baseline_path
        self.kl_threshold = kl_threshold
        self.wasserstein_threshold = wasserstein_threshold
        self.baseline_scores = self._load_baseline()
    
    def _load_baseline(self) -> Optional[np.ndarray]:
        """Load baseline fusion scores."""
        if not Path(self.baseline_path).exists():
            logger.warning(f"Baseline file not found: {self.baseline_path}")
            return None
        
        try:
            with open(self.baseline_path, 'r') as f:
                data = json.load(f)
            scores = np.array(data.get('scores', []))
            logger.info(f"Loaded baseline with {len(scores)} scores")
            return scores
        except Exception as e:
            logger.error(f"Failed to load baseline: {e}")
            return None
    
    def save_baseline(self, scores: List[float]):
        """
        Save baseline scores.
        
        Args:
            scores: List of fusion scores
        """
        Path(self.baseline_path).parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            "scores": scores,
            "created_at": datetime.utcnow().isoformat(),
            "sample_count": len(scores)
        }
        
        with open(self.baseline_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        self.baseline_scores = np.array(scores)
        logger.info(f"Saved baseline with {len(scores)} scores")
    
    def _parse_log_scores(self, log_path: str, hours: int) -> List[float]:
        """
        Parse fusion scores from log file.
        
        Args:
            log_path: Path to JSONL log
            hours: Time window
        
        Returns:
            List of fusion scores
        """
        if not Path(log_path).exists():
            return []
        
        cutoff_time = datetime.now(timezone.utc) - timedelta(hours=hours)
        scores = []
        
        try:
            with open(log_path, 'r') as f:
                for line in f:
                    if line.strip():
                        event = json.loads(line)
                        
                        # Parse timestamp
                        timestamp_str = event.get('timestamp', '')
                        try:
                            event_time = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
                            if event_time.tzinfo is None:
                                event_time = event_time.replace(tzinfo=timezone.utc)
                            if event_time >= cutoff_time:
                                score = event.get('fusion_score')
                                if score is not None:
                                    scores.append(float(score))
                        except Exception:
                            continue
        
        except Exception as e:
            logger.error(f"Error parsing log file: {e}")
        
        return scores
    
    def _compute_histogram(self, scores: np.ndarray, bins: int = 20) -> np.ndarray:
        """
        Compute normalized histogram.
        
        Args:
            scores: Array of scores
            bins: Number of bins
        
        Returns:
            Normalized histogram
        """
        hist, _ = np.histogram(scores, bins=bins, range=(0, 1))
        # Normalize to probability distribution
        hist = hist.astype(float)
        hist = hist / hist.sum() if hist.sum() > 0 else hist
        # Add small epsilon to avoid log(0) in KL divergence
        hist = hist + 1e-10
        hist = hist / hist.sum()
        return hist
    
    def _compute_kl_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        """
        Compute KL divergence between two distributions.
        
        Args:
            p: Baseline distribution
            q: Current distribution
        
        Returns:
            KL divergence (non-negative)
        """
        # KL(P || Q) = sum(P * log(P / Q))
        kl = kl_div(p, q)
        return float(np.sum(kl))
    
    def detect_drift(
        self,
        log_path: str,
        tenant_id: Optional[str] = None,
        hours: int = 24
    ) -> Dict[str, Any]:
        """
        Detect drift in recent data vs baseline.
        
        Args:
            log_path: Path to log file
            tenant_id: Tenant ID (for metadata)
            hours: Time window for current data
        
        Returns:
            Drift detection result
        """
        # Parse current scores
        current_scores = self._parse_log_scores(log_path, hours)
        
        if len(current_scores) < 10:
            logger.warning("Insufficient data for drift detection")
            return {
                "drift_detected": False,
                "reason": "insufficient_data",
                "current_samples": int(len(current_scores)),
                "sample_count": int(len(current_scores)),
                "baseline_count": 0,
                "kl_divergence": 0.0,
                "wasserstein_distance": 0.0,
                "kl_threshold": float(self.kl_threshold),
                "wasserstein_threshold": float(self.wasserstein_threshold)
            }
        
        current_scores = np.array(current_scores)
        
        # If no baseline, use current as baseline
        if self.baseline_scores is None or len(self.baseline_scores) < 10:
            logger.info("No baseline found, using current data as baseline")
            self.save_baseline(current_scores.tolist())
            return {
                "drift_detected": False,
                "reason": "baseline_established",
                "baseline_samples": int(len(current_scores)),
                "current_samples": int(len(current_scores)),
                "sample_count": int(len(current_scores)),
                "baseline_count": int(len(current_scores)),
                "kl_divergence": 0.0,
                "wasserstein_distance": 0.0,
                "kl_threshold": float(self.kl_threshold),
                "wasserstein_threshold": float(self.wasserstein_threshold)
            }
        
        # Compute histograms
        baseline_hist = self._compute_histogram(self.baseline_scores)
        current_hist = self._compute_histogram(current_scores)
        
        # Compute KL divergence
        kl_div_value = self._compute_kl_divergence(baseline_hist, current_hist)
        
        # Compute Wasserstein distance (Earth Mover's Distance)
        wass_dist = wasserstein_distance(self.baseline_scores, current_scores)
        
        # Detect drift
        drift_detected = bool(
            kl_div_value > self.kl_threshold or
            wass_dist > self.wasserstein_threshold
        )
        
        result = {
            "drift_detected": drift_detected,
            "kl_divergence": round(float(kl_div_value), 6),
            "wasserstein_distance": round(float(wass_dist), 6),
            "kl_threshold": float(self.kl_threshold),
            "wasserstein_threshold": float(self.wasserstein_threshold),
            "baseline_samples": int(len(self.baseline_scores)),
            "current_samples": int(len(current_scores)),
            "sample_count": int(len(current_scores)),
            "baseline_count": int(len(self.baseline_scores)),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tenant_id": tenant_id,
            "baseline_stats": {
                "mean": round(float(np.mean(self.baseline_scores)), 4),
                "std": round(float(np.std(self.baseline_scores)), 4)
            },
            "current_stats": {
                "mean": round(float(np.mean(current_scores)), 4),
                "std": round(float(np.std(current_scores)), 4)
            }
        }
        
        # Store in database
        if self.database:
            drift_record = {
                "tenant_id": tenant_id,
                "kl_divergence": result['kl_divergence'],
                "wasserstein_distance": result['wasserstein_distance'],
                "drift_detected": drift_detected,
                "baseline_samples": len(self.baseline_scores),
                "current_samples": len(current_scores),
                "metadata": {
                    "baseline_mean": result['baseline_stats']['mean'],
                    "current_mean": result['current_stats']['mean']
                }
            }
            self.database.insert_drift_record(drift_record)
        
        logger.info(f"Drift detection: {drift_detected} (KL={kl_div_value:.4f}, Wass={wass_dist:.4f})")
        
        return result
    
    def get_drift_history(
        self,
        tenant_id: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Get drift detection history.
        
        Args:
            tenant_id: Filter by tenant
            limit: Max records
        
        Returns:
            List of drift records
        """
        if not self.database:
            return []
        
        return self.database.get_drift_history(tenant_id, limit)
    
    def update_baseline(self, log_path: str, hours: int = 168):
        """
        Update baseline from recent data.
        
        Args:
            log_path: Log file path
            hours: Time window (default: 1 week)
        """
        scores = self._parse_log_scores(log_path, hours)
        
        if len(scores) >= 100:
            self.save_baseline(scores)
            logger.info(f"Updated baseline with {len(scores)} scores from last {hours} hours")
        else:
            logger.warning(f"Insufficient data to update baseline: {len(scores)} scores")
