import numpy as np
import torch
import torch.nn as nn

# Local Attention
class LocalAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4, window_size=3):
        super(LocalAttention, self).__init__()
        self.window_size = window_size
        self.attention = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x shape: [batch, sequence, features]
        seq_len = x.size(1)

        # Create a local attention mask
        mask = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
        for i in range(seq_len):
            start = max(0, i - self.window_size)
            end = min(seq_len, i + self.window_size + 1)
            mask[i, start:end] = False
        attention_output, _ = self.attention(x, x, x, attn_mask=mask)
        return self.norm(x + attention_output)

# Federated HyperGrid Transformer
class FederatedHyperGridTransformer(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_heads=4, num_layers=2):
        super(FederatedHyperGridTransformer, self).__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.local_attention = LocalAttention(embed_dim=hidden_dim, num_heads=num_heads, window_size=3)
        self.output_projection = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        x = self.input_projection(x) # Input projection
        x = self.transformer(x) # HyperGrid-style Transformer processing

        # Added operation:
        x = self.local_attention(x)  # Local Attention
        x = self.output_projection(x)  # Restore original feature dimension
        return x


# Data Harmonization
def FHGT_LA(Data):
    Data = np.asarray(Data)
    if Data.dtype == object:
        Data = np.asarray(Data.tolist(), dtype=np.float32 )
    else:
        Data = Data.astype(np.float32)

    original_shape = Data.shape
    if Data.ndim == 1:
        Data = Data.reshape(-1, 1)

    elif Data.ndim > 2:
        Data = Data.reshape(Data.shape[0], -1)

    Data = np.nan_to_num(Data, nan=0.0, posinf=0.0, neginf=0.0)
    mean = np.mean(Data, axis=0, keepdims=True)
    std = np.std(Data, axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    normalized_data = (Data - mean) / std
    X = torch.tensor(normalized_data, dtype=torch.float32) # Convert to PyTorch tensor
    X = X.unsqueeze(1)

    # FHGT-LA
    input_dim = X.shape[-1]
    model = FederatedHyperGridTransformer(input_dim=input_dim, hidden_dim=64, num_heads=4, num_layers=2)
    model.eval()
    with torch.no_grad():
        harmonized = model(X)
    harmonized = harmonized.squeeze(1)
    harmonized = harmonized.numpy()
    return harmonized



