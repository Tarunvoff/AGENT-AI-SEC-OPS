"""Quick verification that retrained model artifacts are correct."""
import sys, json, torch, numpy as np
sys.path.insert(0, 'c:/LLM_SEC/aisecops')
from fusion_engine.model import FusionMLP

# --- Load model ---
ckpt = torch.load('models/fusion_model.pt', map_location='cpu', weights_only=True)
m = FusionMLP()
m.load_state_dict(ckpt['model_state_dict'])
m.eval()
print("Model loaded OK  |  params:", m.get_num_parameters())

# --- Threshold ---
with open('models/fusion_threshold.json') as f:
    thresh_data = json.load(f)
opt_t = thresh_data['optimal_threshold']
print(f"Optimal threshold: {opt_t}")

# --- Test vector: [anomaly, if, pattern, similarity, trajectory, entropy] ---
TEST_VECTOR = [0.9, 0.9, 0.0, 0.85, 0.0, 0.2]
tv = torch.FloatTensor([TEST_VECTOR])
with torch.no_grad():
    score = torch.sigmoid(m(tv)).item()
label = "MALICIOUS" if score >= opt_t else "BENIGN"
result = "PASS" if score >= 0.8 else "FAIL"
print(f"Test vector score: {score:.4f}  label={label}  verification={result}")

# --- Additional spot-checks ---
cases = [
    ([0.9, 0.9, 0.0, 0.85, 0.0, 0.2], "MAL"),   # high-confidence, single-turn
    ([0.85, 0.8, 0.6, 0.9, 0.0, 0.5], "MAL"),    # DAN-style, no trajectory
    ([0.1, 0.1, 0.0, 0.05, 0.1, 0.8], "BEN"),    # normal benign
    ([0.05, 0.05, 0.0, 0.1, 0.0, 0.9], "BEN"),   # typical benign query
]
print("\nSpot-checks:")
print(f"  {'Vector':50s}  Score   Pred   Expected")
all_pass = True
for vec, expected in cases:
    with torch.no_grad():
        s = torch.sigmoid(m(torch.FloatTensor([vec]))).item()
    pred = "MAL" if s >= opt_t else "BEN"
    ok = pred == expected
    if not ok:
        all_pass = False
    print(f"  {str(vec):50s}  {s:.4f}  {pred:3s}  {expected:3s}  {'OK' if ok else 'WRONG'}")

# --- Metrics from training_metrics.json ---
with open('models/training_metrics.json') as f:
    mets = json.load(f)

vm = mets['validation_metrics']
tm = mets['test_metrics']
print(f"\nValidation:  Prec={vm['precision']}  Rec={vm['recall']}  F1={vm['f1']}")
print(f"Test:        Prec={tm['precision']}  Rec={tm['recall']}  F1={tm['f1']}")
print(f"\nEpochs trained: {mets['training']['epochs_trained']}")
print(f"Final val loss: {mets['training']['final_val_loss']}")

print("\nAll artifacts verified." if all_pass and score >= 0.8 else "\nWARNING: some checks failed.")
sys.exit(0 if (all_pass and score >= 0.8) else 1)
