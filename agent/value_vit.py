import torch
from torch import nn

from agent.noisy_nn import NoisyLinear

class PatchEmbedding(nn.Module):
    def __init__(self, patch_size=1, in_channels=8, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x
class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, seq_len):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len + 1, embed_dim))

    def forward(self, x):
        return x + self.pos_embed
class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, x):
        return self.attn(x, x, x, need_weights=False)[0]
class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_dim):
        super().__init__()
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.mlp = nn.Sequential(
            NoisyLinear(embed_dim, mlp_dim),
            nn.ReLU(),
            NoisyLinear(mlp_dim, embed_dim)
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class ValueViT(nn.Module):
    """
    Chess Visual Transformer for Value Estimation.
    - Input: Tensor of shape (B, 17, 8, 8)
        - Planes 0-5:   White pieces (P, N, B, R, Q, K)
        - Planes 6-11:  Black pieces (P, N, B, R, Q, K)
        - Plane 12:     Turn (1.0 for White, 0.0 for Black)
        - Plane 13:     White Queenside castling rights (1.0 or 0.0)
        - Plane 14:     White Kingside castling rights (1.0 or 0.0)
        - Plane 15:     Black Queenside castling rights (1.0 or 0.0)
        - Plane 16:     Black Kingside castling rights (1.0 or 0.0)
    - Output: Tensor of shape (B, 1) representing unbounded White-centric expected return
    """
    def __init__(self, img_size=8, in_channels=17, patch_size=1, embed_dim=256,
        num_heads=8, depth=4, mlp_dim=512):
        super().__init__()
        self.patch_embedding = PatchEmbedding(patch_size, in_channels, embed_dim)
        self.pos_encoding = PositionalEncoding(embed_dim, (img_size // patch_size) ** 2)
        self.transformer_blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_dim) for _ in range(depth)
        ])
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.mlp_value_func = NoisyLinear(embed_dim, 1)

    def reset_noise(self, num_envs: int | None = None):
        """Resets shared or per-environment exploration noise across all NoisyLinear layers."""
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise(num_envs=num_envs)

    def set_noise(self, enabled: bool):
        """Enables or disables NoisyLinear exploration noise during training."""
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.use_noise = enabled

    def reset_sigma(self, std_init: float | None = None):
        """Re-initializes noise standard deviation across all NoisyLinear layers."""
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_sigma(std_init=std_init)

    @torch.amp.autocast( # pyright: ignore[reportPrivateImportUsage]
        device_type="cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    )
    def forward(self, x, env_ids: torch.Tensor | None = None):
        if not x.is_floating_point():
            x = x.float()
        B = x.size(0)
        x = self.patch_embedding(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = self.pos_encoding(x)
        for block in self.transformer_blocks:
            x = block(x)
        x_0 = x[:, 0]  # CLS token
        return self.mlp_value_func(x_0, env_ids=env_ids).float()
