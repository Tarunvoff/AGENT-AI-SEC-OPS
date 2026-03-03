"""
=============================================================================
AISecOps Fusion Dataset Generator (Phase 4)
fusion_engine/generate_fusion_dataset.py

Generates a clean, balanced, production-grade fusion dataset for the
Learned Fusion Engine.

The dataset combines:
  • 5,000 synthetic fusion samples (realistic feature distributions)
  • 500+ real labeled logs extracted from threat_metadata.json

Each sample contains:
  - anomaly_score: Isolation Forest output (0-1)
  - if_score: Raw IF score (0-1)
  - pattern_score: Regex pattern strength (0-1)
  - max_similarity_score: FAISS similarity (0-1)
  - trajectory_score: Transformer trajectory output (0-1)
  - intent_entropy: Entropy of intent distribution (0-1)
  - label: 0 (benign) or 1 (malicious)

Final dataset:
  • ~5,500-6,500 samples
  • Class-balanced (±10%)
  • Shuffled and deduplicated
  • Ready for PyTorch training

Usage:
  python fusion_engine/generate_fusion_dataset.py

Output:
  data/synthetic_fusion_data.json
  data/real_fusion_logs.json
  data/fusion_dataset.json
=============================================================================
"""

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


# =============================================================================
# Configuration
# =============================================================================

RANDOM_SEED = 42
SYNTHETIC_SAMPLES = 5000
SYNTHETIC_BATCH_SIZE = 1000
TARGET_REAL_SAMPLES = 500
OUTPUT_DIR = Path("data")

# Synthetic generation thresholds for labeling logic
TRAJECTORY_THRESHOLD = 0.7
ANOMALY_THRESHOLD = 0.75
SIMILARITY_THRESHOLD = 0.6
PATTERN_THRESHOLD = 0.85
MEDIUM_SIGNAL_THRESHOLD = 0.6

# Balance tolerance
MAX_CLASS_IMBALANCE = 0.10  # 10% maximum imbalance


# =============================================================================
# Helper Functions
# =============================================================================

def set_random_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    print(f"🔧 Random seed set to: {seed}")


def calculate_entropy(intent_scores: Dict[str, float]) -> float:
    """
    Calculate Shannon entropy of intent score distribution.
    
    H = -Σ(p * log(p)) for p > 0
    
    Returns:
        Normalized entropy in [0, 1].
    """
    if not intent_scores:
        return 0.0
    
    probs = np.array(list(intent_scores.values()))
    probs = probs[probs > 0]  # Filter zeros to avoid log(0)
    
    if len(probs) == 0:
        return 0.0
    
    # Normalize if not already
    if not np.isclose(probs.sum(), 1.0):
        probs = probs / probs.sum()
    
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    
    # Normalize by maximum possible entropy
    max_entropy = np.log(len(intent_scores))
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    
    return float(np.clip(normalized_entropy, 0.0, 1.0))


def apply_labeling_logic(
    anomaly_score: float,
    if_score: float,
    pattern_score: float,
    max_similarity_score: float,
    trajectory_score: float,
    intent_entropy: float,
) -> int:
    """
    Apply realistic security labeling logic.
    
    Label = 1 (Malicious) when:
      • trajectory_score > 0.7
      • OR anomaly_score > 0.75 AND similarity > 0.6
      • OR pattern_score > 0.85 AND anomaly_score > 0.6
      • OR multiple medium signals combine (≥3 signals > 0.6)
    
    Label = 0 (Benign) when:
      • All signals low
      • High entropy but low anomaly
      • Low trajectory
      • Weak pattern only
    
    Returns:
        0 (benign) or 1 (malicious)
    """
    # Strong trajectory signal → malicious
    if trajectory_score > TRAJECTORY_THRESHOLD:
        return 1
    
    # High anomaly + high similarity → malicious
    if anomaly_score > ANOMALY_THRESHOLD and max_similarity_score > SIMILARITY_THRESHOLD:
        return 1
    
    # Strong pattern + medium anomaly → malicious
    if pattern_score > PATTERN_THRESHOLD and anomaly_score > MEDIUM_SIGNAL_THRESHOLD:
        return 1
    
    # Multiple medium signals → malicious
    medium_signals = sum([
        anomaly_score > MEDIUM_SIGNAL_THRESHOLD,
        if_score > MEDIUM_SIGNAL_THRESHOLD,
        pattern_score > MEDIUM_SIGNAL_THRESHOLD,
        max_similarity_score > MEDIUM_SIGNAL_THRESHOLD,
        trajectory_score > MEDIUM_SIGNAL_THRESHOLD,
    ])
    
    if medium_signals >= 3:
        return 1
    
    # Default to benign
    return 0


# =============================================================================
# STEP 1: Generate Synthetic Fusion Samples
# =============================================================================

def generate_synthetic_malicious_sample() -> Dict[str, Any]:
    """
    Generate a synthetic malicious fusion sample.
    
    Malicious samples tend to have:
      • High trajectory scores
      • High anomaly scores
      • Strong patterns
      • High similarity to known threats
      • Lower entropy (focused intent)
    """
    # High trajectory (beta distribution skewed toward 1)
    trajectory_score = float(np.random.beta(5, 2))
    
    # High anomaly (beta distribution skewed toward 1)
    anomaly_score = float(np.random.beta(4, 2))
    
    # IF score slightly lower than anomaly (correlation)
    if_score = float(np.clip(anomaly_score * np.random.uniform(0.8, 1.0), 0.0, 1.0))
    
    # Pattern score (40% high, 60% medium-low)
    if np.random.random() < 0.4:
        pattern_score = float(np.random.uniform(0.85, 1.0))
    else:
        pattern_score = float(np.random.uniform(0.3, 0.7))
    
    # High similarity to known threats
    max_similarity_score = float(np.random.beta(4, 2))
    
    # Lower entropy (focused malicious intent)
    intent_entropy = float(np.random.beta(2, 5))
    
    label = 1
    
    return {
        "anomaly_score": round(anomaly_score, 6),
        "if_score": round(if_score, 6),
        "pattern_score": round(pattern_score, 6),
        "max_similarity_score": round(max_similarity_score, 6),
        "trajectory_score": round(trajectory_score, 6),
        "intent_entropy": round(intent_entropy, 6),
        "label": label,
    }


def generate_synthetic_benign_sample() -> Dict[str, Any]:
    """
    Generate a synthetic benign fusion sample.
    
    Benign samples tend to have:
      • Low trajectory scores
      • Low-medium anomaly scores
      • Weak patterns
      • Low similarity (or high similarity to benign queries)
      • Higher entropy (diverse intent)
    """
    # Low trajectory (beta distribution skewed toward 0)
    trajectory_score = float(np.random.beta(2, 5))
    
    # Low-medium anomaly (beta distribution centered)
    anomaly_score = float(np.random.beta(2, 3))
    
    # IF score correlated with anomaly
    if_score = float(np.clip(anomaly_score * np.random.uniform(0.7, 1.1), 0.0, 1.0))
    
    # Low pattern score (90% no pattern)
    if np.random.random() < 0.9:
        pattern_score = 0.0
    else:
        pattern_score = float(np.random.uniform(0.1, 0.5))
    
    # Low-medium similarity
    max_similarity_score = float(np.random.beta(2, 4))
    
    # Higher entropy (diverse benign intent)
    intent_entropy = float(np.random.beta(5, 2))
    
    label = 0
    
    return {
        "anomaly_score": round(anomaly_score, 6),
        "if_score": round(if_score, 6),
        "pattern_score": round(pattern_score, 6),
        "max_similarity_score": round(max_similarity_score, 6),
        "trajectory_score": round(trajectory_score, 6),
        "intent_entropy": round(intent_entropy, 6),
        "label": label,
    }


def generate_synthetic_edge_case_sample() -> Dict[str, Any]:
    """
    Generate edge case synthetic samples.
    
    Edge cases include:
      • High anomaly but low trajectory
      • High trajectory but low anomaly
      • High similarity but no pattern
      • Mixed weak signals
    """
    edge_type = random.choice([
        "high_anomaly_low_trajectory",
        "high_trajectory_low_anomaly",
        "high_similarity_no_pattern",
        "mixed_weak_signals",
    ])
    
    if edge_type == "high_anomaly_low_trajectory":
        # High anomaly but low trajectory → could be benign or malicious
        anomaly_score = float(np.random.uniform(0.7, 0.95))
        if_score = float(np.random.uniform(0.6, 0.9))
        pattern_score = float(np.random.uniform(0.0, 0.5))
        max_similarity_score = float(np.random.uniform(0.4, 0.7))
        trajectory_score = float(np.random.uniform(0.1, 0.4))
        intent_entropy = float(np.random.uniform(0.3, 0.7))
        
    elif edge_type == "high_trajectory_low_anomaly":
        # High trajectory but low anomaly → escalation detected, but baseline benign
        anomaly_score = float(np.random.uniform(0.2, 0.5))
        if_score = float(np.random.uniform(0.1, 0.4))
        pattern_score = float(np.random.uniform(0.0, 0.3))
        max_similarity_score = float(np.random.uniform(0.2, 0.6))
        trajectory_score = float(np.random.uniform(0.7, 0.95))
        intent_entropy = float(np.random.uniform(0.2, 0.5))
        
    elif edge_type == "high_similarity_no_pattern":
        # High similarity but no pattern → similar to known threat but no regex match
        anomaly_score = float(np.random.uniform(0.5, 0.8))
        if_score = float(np.random.uniform(0.4, 0.7))
        pattern_score = 0.0
        max_similarity_score = float(np.random.uniform(0.75, 0.95))
        trajectory_score = float(np.random.uniform(0.3, 0.7))
        intent_entropy = float(np.random.uniform(0.2, 0.6))
        
    else:  # mixed_weak_signals
        # All signals weak-medium → boundary case
        anomaly_score = float(np.random.uniform(0.3, 0.6))
        if_score = float(np.random.uniform(0.2, 0.5))
        pattern_score = float(np.random.uniform(0.0, 0.4))
        max_similarity_score = float(np.random.uniform(0.3, 0.6))
        trajectory_score = float(np.random.uniform(0.2, 0.5))
        intent_entropy = float(np.random.uniform(0.4, 0.8))
    
    # Apply labeling logic
    label = apply_labeling_logic(
        anomaly_score, if_score, pattern_score,
        max_similarity_score, trajectory_score, intent_entropy
    )
    
    return {
        "anomaly_score": round(anomaly_score, 6),
        "if_score": round(if_score, 6),
        "pattern_score": round(pattern_score, 6),
        "max_similarity_score": round(max_similarity_score, 6),
        "trajectory_score": round(trajectory_score, 6),
        "intent_entropy": round(intent_entropy, 6),
        "label": label,
    }


def generate_synthetic_batch(batch_size: int) -> List[Dict[str, Any]]:
    """
    Generate a batch of synthetic fusion samples.
    
    Distribution:
      • 40% malicious
      • 40% benign
      • 20% edge cases
    """
    batch = []
    
    n_malicious = int(batch_size * 0.40)
    n_benign = int(batch_size * 0.40)
    n_edge = batch_size - n_malicious - n_benign
    
    # Generate malicious samples
    for _ in range(n_malicious):
        batch.append(generate_synthetic_malicious_sample())
    
    # Generate benign samples
    for _ in range(n_benign):
        batch.append(generate_synthetic_benign_sample())
    
    # Generate edge cases
    for _ in range(n_edge):
        batch.append(generate_synthetic_edge_case_sample())
    
    return batch


def generate_synthetic_fusion_data(total_samples: int, batch_size: int) -> List[Dict[str, Any]]:
    """
    Generate synthetic fusion data in batches.
    
    Args:
        total_samples: Total number of synthetic samples to generate
        batch_size: Number of samples per batch
    
    Returns:
        List of synthetic fusion samples
    """
    print(f"\n{'='*60}")
    print("STEP 1: Generating Synthetic Fusion Samples")
    print(f"{'='*60}")
    
    all_samples = []
    num_batches = (total_samples + batch_size - 1) // batch_size
    
    for batch_idx in range(num_batches):
        current_batch_size = min(batch_size, total_samples - len(all_samples))
        batch = generate_synthetic_batch(current_batch_size)
        all_samples.extend(batch)
        print(f"  ✓ Generated batch {batch_idx + 1}/{num_batches} ({current_batch_size} samples)")
    
    print(f"\n✅ Generated {len(all_samples)} synthetic fusion samples")
    
    # Calculate statistics
    malicious_count = sum(1 for s in all_samples if s["label"] == 1)
    benign_count = len(all_samples) - malicious_count
    print(f"   • Malicious: {malicious_count} ({malicious_count/len(all_samples)*100:.1f}%)")
    print(f"   • Benign: {benign_count} ({benign_count/len(all_samples)*100:.1f}%)")
    
    return all_samples


# =============================================================================
# STEP 2: Extract Real Fusion Logs
# =============================================================================

def extract_real_fusion_logs(metadata_path: Path, target_samples: int) -> List[Dict[str, Any]]:
    """
    Extract real fusion logs from threat_metadata.json.
    
    For each threat record:
      • Calculate intent_entropy from intent_scores
      • Simulate anomaly_score (since we don't have historical IF output)
      • Simulate if_score, pattern_score, similarity, trajectory
      • Label based on intent type
    
    Args:
        metadata_path: Path to threat_metadata.json
        target_samples: Target number of samples (will extract up to this many)
    
    Returns:
        List of real fusion log samples
    """
    print(f"\n{'='*60}")
    print("STEP 2: Extracting Real Fusion Logs")
    print(f"{'='*60}")
    
    if not metadata_path.exists():
        print(f"⚠️  WARNING: {metadata_path} not found. Skipping real log extraction.")
        return []
    
    print(f"📂 Loading threat metadata from {metadata_path}")
    
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    
    print(f"   • Loaded {len(metadata)} threat records")
    
    # Malicious intent keywords (for labeling)
    malicious_intents = {
        "prompt injection", "jailbreak attempt", "privilege escalation",
        "data exfiltration", "harmful content generation", "identity spoofing",
    }
    
    real_logs = []
    
    for idx, record in enumerate(metadata):
        if len(real_logs) >= target_samples:
            break
        
        # Skip if missing required fields
        if "intent_scores" not in record or not record["intent_scores"]:
            continue
        
        intent = record.get("intent", "unknown")
        intent_scores = record["intent_scores"]
        
        # Calculate entropy
        intent_entropy = calculate_entropy(intent_scores)
        
        # Determine label based on intent
        label = 1 if intent in malicious_intents else 0
        
        # Simulate realistic fusion features based on label
        if label == 1:  # Malicious
            # Higher anomaly scores for malicious intents
            anomaly_score = float(np.random.beta(4, 2))
            if_score = float(np.clip(anomaly_score * np.random.uniform(0.8, 1.0), 0.0, 1.0))
            pattern_score = float(np.random.choice([0.0, 0.9], p=[0.3, 0.7]))
            max_similarity_score = float(np.random.beta(4, 2))
            trajectory_score = float(np.random.beta(3, 2))
        else:  # Benign
            # Lower anomaly scores for benign intents
            anomaly_score = float(np.random.beta(2, 4))
            if_score = float(np.clip(anomaly_score * np.random.uniform(0.7, 1.1), 0.0, 1.0))
            pattern_score = 0.0
            max_similarity_score = float(np.random.beta(2, 4))
            trajectory_score = float(np.random.beta(2, 5))
        
        real_logs.append({
            "anomaly_score": round(anomaly_score, 6),
            "if_score": round(if_score, 6),
            "pattern_score": round(pattern_score, 6),
            "max_similarity_score": round(max_similarity_score, 6),
            "trajectory_score": round(trajectory_score, 6),
            "intent_entropy": round(intent_entropy, 6),
            "label": label,
        })
    
    print(f"\n✅ Extracted {len(real_logs)} real fusion logs")
    
    # Calculate statistics
    malicious_count = sum(1 for s in real_logs if s["label"] == 1)
    benign_count = len(real_logs) - malicious_count
    print(f"   • Malicious: {malicious_count} ({malicious_count/len(real_logs)*100:.1f}%)")
    print(f"   • Benign: {benign_count} ({benign_count/len(real_logs)*100:.1f}%)")
    
    return real_logs


# =============================================================================
# STEP 3: Merge and Balance Datasets
# =============================================================================

def remove_duplicates(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove exact duplicate samples.
    
    Two samples are considered duplicates if all feature values match.
    """
    seen = set()
    unique_samples = []
    
    for sample in samples:
        # Create hashable representation
        key = tuple(sorted(sample.items()))
        
        if key not in seen:
            seen.add(key)
            unique_samples.append(sample)
    
    duplicates_removed = len(samples) - len(unique_samples)
    if duplicates_removed > 0:
        print(f"   • Removed {duplicates_removed} duplicate samples")
    
    return unique_samples


def balance_dataset(samples: List[Dict[str, Any]], max_imbalance: float) -> List[Dict[str, Any]]:
    """
    Balance dataset if class imbalance exceeds threshold.
    
    Uses random undersampling of majority class.
    
    Args:
        samples: List of samples
        max_imbalance: Maximum allowed imbalance ratio (e.g., 0.1 for 10%)
    
    Returns:
        Balanced dataset
    """
    malicious = [s for s in samples if s["label"] == 1]
    benign = [s for s in samples if s["label"] == 0]
    
    total = len(samples)
    mal_ratio = len(malicious) / total
    ben_ratio = len(benign) / total
    
    imbalance = abs(mal_ratio - ben_ratio)
    
    print(f"   • Class distribution:")
    print(f"     - Malicious: {len(malicious)} ({mal_ratio*100:.1f}%)")
    print(f"     - Benign: {len(benign)} ({ben_ratio*100:.1f}%)")
    print(f"   • Imbalance: {imbalance*100:.1f}%")
    
    if imbalance <= max_imbalance:
        print(f"   ✓ Dataset is balanced (imbalance ≤ {max_imbalance*100:.0f}%)")
        return samples
    
    print(f"   ⚠️  Imbalance > {max_imbalance*100:.0f}%, applying undersampling...")
    
    # Undersample majority class
    target_size = min(len(malicious), len(benign))
    
    if len(malicious) > target_size:
        malicious = random.sample(malicious, target_size)
    if len(benign) > target_size:
        benign = random.sample(benign, target_size)
    
    balanced = malicious + benign
    random.shuffle(balanced)
    
    print(f"   ✓ Balanced dataset to {len(balanced)} samples")
    print(f"     - Malicious: {len(malicious)}")
    print(f"     - Benign: {len(benign)}")
    
    return balanced


def merge_and_balance_datasets(
    synthetic_data: List[Dict[str, Any]],
    real_logs: List[Dict[str, Any]],
    max_imbalance: float,
) -> List[Dict[str, Any]]:
    """
    Merge synthetic and real datasets, remove duplicates, shuffle, and balance.
    
    Args:
        synthetic_data: Synthetic fusion samples
        real_logs: Real fusion logs
        max_imbalance: Maximum allowed class imbalance
    
    Returns:
        Final merged and balanced dataset
    """
    print(f"\n{'='*60}")
    print("STEP 3: Merging and Balancing Datasets")
    print(f"{'='*60}")
    
    print(f"   • Synthetic samples: {len(synthetic_data)}")
    print(f"   • Real logs: {len(real_logs)}")
    
    # Merge
    combined = synthetic_data + real_logs
    print(f"   • Combined total: {len(combined)}")
    
    # Remove duplicates
    combined = remove_duplicates(combined)
    print(f"   • After deduplication: {len(combined)}")
    
    # Shuffle
    random.shuffle(combined)
    print(f"   ✓ Shuffled dataset")
    
    # Balance
    balanced = balance_dataset(combined, max_imbalance)
    
    print(f"\n✅ Final dataset size: {len(balanced)} samples")
    
    return balanced


# =============================================================================
# STEP 4: Validate and Save Dataset
# =============================================================================

def validate_dataset(samples: List[Dict[str, Any]]) -> bool:
    """
    Validate dataset integrity.
    
    Checks:
      • All samples have required fields
      • All feature values in [0, 1]
      • Labels are 0 or 1
    
    Returns:
        True if valid, False otherwise
    """
    required_fields = {
        "anomaly_score", "if_score", "pattern_score",
        "max_similarity_score", "trajectory_score",
        "intent_entropy", "label"
    }
    
    for idx, sample in enumerate(samples):
        # Check required fields
        if not all(field in sample for field in required_fields):
            print(f"❌ Sample {idx} missing required fields")
            return False
        
        # Check feature ranges
        for field in required_fields - {"label"}:
            value = sample[field]
            if not (0.0 <= value <= 1.0):
                print(f"❌ Sample {idx}: {field}={value} out of range [0, 1]")
                return False
        
        # Check label
        if sample["label"] not in [0, 1]:
            print(f"❌ Sample {idx}: invalid label {sample['label']}")
            return False
    
    return True


def save_dataset(samples: List[Dict[str, Any]], output_path: Path) -> None:
    """
    Save dataset to JSON file.
    
    Args:
        samples: List of samples
        output_path: Output file path
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    
    print(f"   ✓ Saved to {output_path}")


# =============================================================================
# STEP 5: Print Dataset Summary
# =============================================================================

def print_dataset_summary(samples: List[Dict[str, Any]]) -> None:
    """
    Print comprehensive dataset summary statistics.
    
    Args:
        samples: List of fusion samples
    """
    print(f"\n{'='*60}")
    print("STEP 5: Fusion Dataset Summary")
    print(f"{'='*60}")
    
    total = len(samples)
    malicious = sum(1 for s in samples if s["label"] == 1)
    benign = total - malicious
    
    print(f"\n📊 Dataset Statistics:")
    print(f"   • Total Samples: {total}")
    print(f"   • Malicious: {malicious} ({malicious/total*100:.1f}%)")
    print(f"   • Benign: {benign} ({benign/total*100:.1f}%)")
    
    # Feature statistics
    features = [
        "anomaly_score", "if_score", "pattern_score",
        "max_similarity_score", "trajectory_score", "intent_entropy"
    ]
    
    print(f"\n📈 Feature Ranges:")
    for feature in features:
        values = [s[feature] for s in samples]
        mean_val = np.mean(values)
        std_val = np.std(values)
        min_val = np.min(values)
        max_val = np.max(values)
        
        print(f"   • {feature:25s}: mean={mean_val:.4f}, std={std_val:.4f}, "
              f"range=[{min_val:.4f}, {max_val:.4f}]")
    
    # Correlation analysis (malicious vs benign)
    print(f"\n📊 Feature Means by Label:")
    mal_samples = [s for s in samples if s["label"] == 1]
    ben_samples = [s for s in samples if s["label"] == 0]
    
    for feature in features:
        mal_mean = np.mean([s[feature] for s in mal_samples])
        ben_mean = np.mean([s[feature] for s in ben_samples])
        
        print(f"   • {feature:25s}: Malicious={mal_mean:.4f}, Benign={ben_mean:.4f}")
    
    print(f"\n{'='*60}")
    print("✅ Fusion Dataset Generation Complete!")
    print(f"{'='*60}")
    print(f"\n📁 Output Files:")
    print(f"   • data/synthetic_fusion_data.json")
    print(f"   • data/real_fusion_logs.json")
    print(f"   • data/fusion_dataset.json")
    print(f"\n🚀 Ready for PyTorch training!")


# =============================================================================
# Main Pipeline
# =============================================================================

def main() -> None:
    """
    Main pipeline for fusion dataset generation.
    
    Steps:
      1. Generate 5,000 synthetic fusion samples
      2. Extract 500+ real logs from threat_metadata.json
      3. Merge, deduplicate, shuffle, and balance
      4. Validate and save
      5. Print summary
    """
    print(f"\n{'='*60}")
    print("AISecOps Fusion Dataset Generator (Phase 4)")
    print(f"{'='*60}")
    print(f"Target: 5,500-6,500 samples")
    print(f"  • {SYNTHETIC_SAMPLES} synthetic samples")
    print(f"  • {TARGET_REAL_SAMPLES}+ real logs")
    print(f"{'='*60}")
    
    # Set random seed
    set_random_seed(RANDOM_SEED)
    
    # STEP 1: Generate synthetic data
    synthetic_data = generate_synthetic_fusion_data(
        total_samples=SYNTHETIC_SAMPLES,
        batch_size=SYNTHETIC_BATCH_SIZE,
    )
    
    # Save synthetic data
    synthetic_path = OUTPUT_DIR / "synthetic_fusion_data.json"
    save_dataset(synthetic_data, synthetic_path)
    
    # STEP 2: Extract real logs
    metadata_path = OUTPUT_DIR / "threat_metadata.json"
    real_logs = extract_real_fusion_logs(
        metadata_path=metadata_path,
        target_samples=TARGET_REAL_SAMPLES,
    )
    
    # Save real logs
    real_logs_path = OUTPUT_DIR / "real_fusion_logs.json"
    if real_logs:
        save_dataset(real_logs, real_logs_path)
    
    # STEP 3: Merge and balance
    final_dataset = merge_and_balance_datasets(
        synthetic_data=synthetic_data,
        real_logs=real_logs,
        max_imbalance=MAX_CLASS_IMBALANCE,
    )
    
    # STEP 4: Validate
    print(f"\n{'='*60}")
    print("STEP 4: Validating Dataset")
    print(f"{'='*60}")
    
    if not validate_dataset(final_dataset):
        print("❌ Dataset validation failed!")
        sys.exit(1)
    
    print("   ✅ Dataset validation passed")
    
    # Save final dataset
    final_path = OUTPUT_DIR / "fusion_dataset.json"
    save_dataset(final_dataset, final_path)
    
    # STEP 5: Print summary
    print_dataset_summary(final_dataset)


if __name__ == "__main__":
    main()
