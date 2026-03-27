import torch
from src.minmodel.models.ts2vec import TS2Vec
from src.minmodel.models.transformer_predictor import TransformerPredictor
from src.minmodel.models.joint_predictor import JointTrendPredictor

# Dummy models
ts2vec_model = TS2Vec(input_dim=6, hidden_dim=64, output_dim=128, depth=2)
transformer_model = TransformerPredictor(input_dim=128, output_dim=1)

# Check unfrozen behavior
joint = JointTrendPredictor(ts2vec_model, transformer_model, freeze_ts2vec=False)
x = torch.randn(4, 5, 48, 6) # [B, D, T, F]
out = joint(x)
loss = out.mean()
loss.backward()

# Check gradients on TS2Vec
grad_norm = 0.0
has_grad = False
for name, p in joint.named_parameters():
    if p.grad is not None:
        has_grad = True
        grad_norm += p.grad.norm().item()
        
print(f"Has grad: {has_grad}, Total grad norm: {grad_norm}")
