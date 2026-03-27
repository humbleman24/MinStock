import torch
import torch.nn as nn
from minmodel.models.ts2vec import TS2Vec
from minmodel.models.transformer_predictor import TransformerPredictor

class AttentionPooling(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [Batch, Seq_Len, Features]
        attn_weights = self.attention(x)
        return torch.sum(x * attn_weights, dim=1)

class JointTrendPredictor(nn.Module):
    def __init__(
        self,
        ts2vec_model: nn.Module,
        transformer_predictor: nn.Module,
        pooling_type: str = "last",
        freeze_ts2vec: bool = True
    ):
        super().__init__()
        self.ts2vec = ts2vec_model
        
        if freeze_ts2vec:
            for param in self.ts2vec.parameters():
                param.requires_grad = False
        self.freeze_ts2vec = freeze_ts2vec
                
        self.predictor = transformer_predictor
        self.pooling_type = pooling_type
        
        embed_dim = self.predictor.input_projection.in_features
        if self.pooling_type == "attention":
            self.attention_pooling = AttentionPooling(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: [B, D, T, F]
        """
        B, D, T, F = x.shape
        x_flat = x.view(B * D, T, F)
        
        # 1. Feature Extraction (TS2Vec -> [B*D, T, E])
        # If TS2Vec is frozen, we MUST use it in eval mode so BatchNorm/Dropout behave.
        if getattr(self, 'freeze_ts2vec', True):
            self.ts2vec.eval()
            with torch.no_grad():
                # Some implementations of TS2Vec prefer .encode() when frozen to bypass training augmentations
                if hasattr(self.ts2vec, "encode"):
                    # encode(..., pooling="none") returns the raw [batch, T, E] seq
                    # Note: We must check if the signature takes pooling="none"
                    try:
                        ts2vec_out = self.ts2vec.encode(x_flat, pooling="none")
                    except TypeError:
                        # Fallback if encode doesn't support pooling="none"
                        ts2vec_out = self.ts2vec.encoder(x_flat)
                else:
                    ts2vec_out = self.ts2vec.encoder(x_flat)
        else:
            if hasattr(self.ts2vec, "encoder"):
                ts2vec_out = self.ts2vec.encoder(x_flat)
            else:
                ts2vec_out = self.ts2vec(x_flat)
        
        # 2. Pooling over the time dimension (T)
        if self.pooling_type == "last":
            day_embed = ts2vec_out[:, -1, :] 
        elif self.pooling_type == "mean":
            day_embed = ts2vec_out.mean(dim=1)
        elif self.pooling_type == "max":
            day_embed = ts2vec_out.max(dim=1)[0]
        elif self.pooling_type == "attention":
            day_embed = self.attention_pooling(ts2vec_out)
        else:
            raise ValueError(f"Pooling type {self.pooling_type} not supported")
            
        # 3. Reshape back to [B, D, Hidden]
        transformer_input = day_embed.view(B, D, -1)
        
        # 4. Predict
        out = self.predictor(transformer_input)
        return out
