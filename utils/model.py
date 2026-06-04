import torch
import torch.nn as nn
import torch.nn.functional as F

class DropPath(nn.Module):
    """Implementación de Stochastic Depth (Drop Path) para regularización"""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()  # binariza
        return x.div(keep_prob) * random_tensor

class GRN(nn.Module):
    """Global Response Normalization (Exclusivo de ConvNeXt V2)"""
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

    def forward(self, x):
        # x tiene forma (N, H, W, C)
        Gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x

class LayerNorm2d(nn.Module):
    """LayerNorm que opera directamente sobre formato (N, C, H, W) para evitar usar .permute()"""
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x

class ConvNeXtV2Block(nn.Module):
    """Bloque principal de ConvNeXtV2"""
    def __init__(self, dim, drop_path=0., kernel_size=7):
        super().__init__()
        padding = kernel_size // 2 
        
        # Depthwise Conv (bias=False porque la siguiente capa es una Normalización)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim, bias=False)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim) 
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input_tensor = x
        x = self.dwconv(x)
        
        # Cambiamos formato una sola vez por bloque para las operaciones Pointwise
        x = x.permute(0, 2, 3, 1) # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        x = x.permute(0, 3, 1, 2) # (N, H, W, C) -> (N, C, H, W)

        x = input_tensor + self.drop_path(x)
        return x

class Kenaex_Detector(nn.Module):
    """
    Arquitectura optimizada usando Global Average Pooling.
    """
    def __init__(self, in_chans=3, depths=[2, 2, 6, 6], dims=[96, 192, 384, 768], drop_path_rate=0.2):
        super().__init__()
        
        self.downsample_layers = nn.ModuleList()
        
        # Stem: Reduce de 256x256 a 64x64. Usamos LayerNorm2d.
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0], eps=1e-6)
        )
        self.downsample_layers.append(stem)
        
        # Capas de reducción espacial
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm2d(dims[i], eps=1e-6),
                nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        cur = 0
        
        # Crear los bloques ConvNeXtV2 (4 etapas)
        for i in range(4):
            stage = nn.Sequential(
                *[ConvNeXtV2Block(dim=dims[i], drop_path=dp_rates[cur + j], kernel_size=7) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Clasificador optimizado (Más ligero, evita ~1.18M de parámetros innecesarios)
        self.head = nn.Sequential(
            nn.Dropout(p=0.4),                                
            nn.Conv2d(dims[-1], 1, kernel_size=1)             
        )

    def forward(self, x):
        # x: (Batch, 3, 256, 256)
        
        for i in range(4): 
            # ¡Mira qué limpio queda esto ahora gracias a LayerNorm2d!
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            
        # Colapso a 1x1
        x = self.global_pool(x) # Salida: (Batch, 768, 1, 1)
        
        # Predicción final
        x = self.head(x)        # Salida: (Batch, 1, 1, 1)
        
        # Aplanar para la función de pérdida (BCEWithLogitsLoss)
        x = x.flatten(1)        # Salida: (Batch, 1)
        
        return x

if __name__ == "__main__":
    import torch

    modelo = Kenaex_Detector()
    modelo.eval()
    modelo = modelo.to(memory_format=torch.channels_last)

    tensor_prueba = torch.randn(2, 3, 256, 256).to(memory_format=torch.channels_last)

    print("=" * 60)
    print(f"  INPUT:  {tuple(tensor_prueba.shape)}")
    print("=" * 60)

    x = tensor_prueba

    for i in range(4):
        # Downsample / Stem
        x = modelo.downsample_layers[i](x)
        label = "Stem" if i == 0 else f"Downsample {i}"
        print(f"  [{label}]       → {tuple(x.shape)}")

        # Stage (cada bloque dentro del stage)
        for j, bloque in enumerate(modelo.stages[i]):
            x = bloque(x)
            print(f"    Stage {i+1} | Bloque {j+1}  → {tuple(x.shape)}")

    x = modelo.global_pool(x)
    print("-" * 60)
    print(f"  [GlobalAvgPool]      → {tuple(x.shape)}")

    x = modelo.head(x)
    print(f"  [Head (Dropout+Conv1x1)] → {tuple(x.shape)}")

    x = x.flatten(1)
    print(f"  [Flatten]            → {tuple(x.shape)}")
    print("=" * 60)
    print(f"  OUTPUT FINAL:  {tuple(x.shape)}  ✓ esperado: (2, 1)")
    print(f"  Parámetros entrenables: {sum(p.numel() for p in modelo.parameters() if p.requires_grad):,}")
    print("=" * 60)
