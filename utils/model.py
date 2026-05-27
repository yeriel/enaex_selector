import torch
import torch.nn as nn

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

class ConvNeXtV2Block(nn.Module):
    """Bloque principal de ConvNeXtV2"""
    def __init__(self, dim, drop_path=0.):
        super().__init__()
        # Depthwise Conv
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        # Pointwise Conv 1 (expansión)
        self.pwconv1 = nn.Linear(dim, 4 * dim) 
        self.act = nn.GELU()
        # Global Response Normalization (GRN)
        self.grn = GRN(4 * dim)
        # Pointwise Conv 2 (compresión)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input_tensor = x
        x = self.dwconv(x)
        
        # Cambiamos formato para LayerNorm, Linear y GRN que operan mejor en el último canal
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
    Arquitectura customizada de ConvNeXtV2.
    Reduce una imagen de 256x256 espacialmente hasta 1x1 mediante convoluciones.
    """
    def __init__(self, in_chans=3, depths=[2, 2, 2, 2, 2, 2, 2], dims=[64, 128, 256, 512, 512, 512, 512], drop_path_rate=0.):
        super().__init__()
        
        self.downsample_layers = nn.ModuleList()
        
        # Stem: Reduce de 256x256 a 64x64
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            nn.LayerNorm(dims[0], eps=1e-6).to(memory_format=torch.channels_last)
        )
        self.downsample_layers.append(stem)
        
        # Capas de reducción espacial (Downsampling)
        # Esto reduce: 64->32, 32->16, 16->8, 8->4, 4->2, 2->1
        for i in range(6):
            downsample_layer = nn.Sequential(
                nn.LayerNorm(dims[i], eps=1e-6).to(memory_format=torch.channels_last),
                nn.Conv2d(dims[i], dims[i+1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))] 
        cur = 0
        
        # Crear los bloques ConvNeXtV2 para cada resolución
        for i in range(7):
            stage = nn.Sequential(
                *[ConvNeXtV2Block(dim=dims[i], drop_path=dp_rates[cur + j]) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        # Clasificador Fully Convolutional (Conv 1x1 directa)
        self.head = nn.Sequential(
            nn.Conv2d(dims[-1], dims[-1] * 2, kernel_size=1), # Expande los canales (ej. 512 -> 1024)
            nn.GELU(),                                        # Activación no lineal
            nn.Dropout(p=0.4),                                # Evita el sobreajuste (Overfitting)
            nn.Conv2d(dims[-1] * 2, 1, kernel_size=1)         # Contrae a la decisión final binaria
        )

    def forward(self, x):
        # x entra como (Batch, 3, 256, 256)
        for i in range(7):
            # Adaptación necesaria para que LayerNorm reciba los canales al final
            if i == 0:
                x = self.downsample_layers[i][0](x)
                x = x.permute(0, 2, 3, 1)
                x = self.downsample_layers[i][1](x)
                x = x.permute(0, 3, 1, 2)
            else:
                x = x.permute(0, 2, 3, 1)
                x = self.downsample_layers[i][0](x)
                x = x.permute(0, 3, 1, 2)
                x = self.downsample_layers[i][1](x)
                
            x = self.stages[i](x)
            
        # Al salir del loop, la resolución es exactamente 1x1: (Batch, 512, 1, 1)
        
        # Clasificación
        x = self.head(x)      # Convolución 1x1. Salida: (Batch, 1, 1, 1)
        
        # Aplanado final para compatibilidad con BCEWithLogitsLoss
        x = x.flatten(1)      # Salida final: (Batch, 1)
        
        return x

if __name__ == "__main__":
    modelo = Kenaex_Detector()
    tensor_prueba = torch.randn(2, 3, 256, 256) # Batch de 2 imágenes simuladas
    salida = modelo(tensor_prueba)
    
    print(f"Forma del tensor de entrada: {tensor_prueba.shape}")
    print(f"Forma del tensor de salida:  {salida.shape}") # Debería imprimir torch.Size([2, 1])

