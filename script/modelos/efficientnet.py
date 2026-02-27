#trainmodel
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from transformers import ViTModel, ViTConfig
from efficientnet_pytorch import EfficientNet



class CustomEfficientNetLou(nn.Module):
    def __init__(self, num_classes=8, model_name='efficientnet-b0', pretrained=True, dropout_rate=0.3):
        super(CustomEfficientNetLou, self).__init__()
        
        if pretrained:
            self.model = EfficientNet.from_pretrained(model_name)
        else:
            self.model = EfficientNet.from_name(model_name)
        
        
        num_features = self.model._fc.in_features 
        self.dropout = nn.Dropout(p=dropout_rate)  
        self.model._fc = nn.Linear(num_features, num_classes)  

    def forward(self, x):
        x = self.model.extract_features(x)  
        x = self.model._avg_pooling(x)  
        x = x.flatten(start_dim=1)  
        x = self.dropout(x)  
        outputs = self.model._fc(x)  
        return outputs



# Modelo que o autor usou
class CustomEfficientNet(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomEfficientNet, self).__init__()

        # Carrega o modelo sem pesos pré-treinados (random initialization)
        self.model = models.efficientnet_b0(weights=None)

        # Modifica o classificador
        self.model.classifier[0] = nn.Dropout(p=dropout)
        self.model.classifier[1] = nn.Linear(
            self.model.classifier[1].in_features, num_classes
        )

    def forward(self, x):
        return self.model(x)

# somente realiza a classificação 
class CustomEfficientNetNatural(nn.Module):
    def __init__(self,num_classes=8, dropout=0.1, bottleneck_dim=None):
        super(CustomEfficientNetNatural, self).__init__()
        self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.model.classifier[0] = nn.Dropout(p=dropout)
        self.model.classifier[1] = nn.Linear(self.model.classifier[1].in_features, num_classes)
 
    def forward(self, x):
        return self.model(x)
    
# Extrai o embedding 
class CustomEfficientNetEmb(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1, bottleneck_dim=None):
        super(CustomEfficientNetEmb, self).__init__()
        self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)

        # Guardar dimensões do embedding original
        self.embedding_dim = self.model.classifier[1].in_features

        # Substituir classifier para refletir dropout + classifier
        self.model.classifier[0] = nn.Dropout(p=dropout)
        self.model.classifier[1] = nn.Linear(self.embedding_dim, num_classes)

    def forward(self, x, return_embedding=False):
        # Extrair todas as features convolucionais
        x = self.model.features(x)
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)  # ← Aqui é o embedding de imagem

        if return_embedding:
            return x  # retorna só o vetor de embedding

        x = self.model.classifier(x)  # normal: passa pelo dropout + linear
        return x
# classifica com a f1 a f3 e Fusão de tds os embaddings
class CustomEfficientNetGAP(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1, bottleneck_dim=256):
        super(CustomEfficientNetGAP, self).__init__()

        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        features = list(base.features.children())

        self.stage1 = nn.Sequential(*features[0:2])
        self.stage2 = nn.Sequential(*features[2:4])
        self.stage3 = nn.Sequential(*features[4:6])
        self.stage4 = nn.Sequential(*features[6:])

        self.gap1 = nn.AdaptiveAvgPool2d(1)
        self.gap2 = nn.AdaptiveAvgPool2d(1)
        self.gap3 = nn.AdaptiveAvgPool2d(1)
        self.gap4 = nn.AdaptiveAvgPool2d(1)

        TAM = 128
        self.proj1 = nn.Linear(16, TAM)
        self.proj2 = nn.Linear(40, TAM)
        self.proj3 = nn.Linear(112, TAM)
        self.proj4 = nn.Linear(1280, TAM)

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(TAM * 4, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )

    def forward(self, x, return_embedding=False):
        x1 = self.stage1(x)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)

        f1 = self.proj1(self.gap1(x1).flatten(1))
        f2 = self.proj2(self.gap2(x2).flatten(1))
        f3 = self.proj3(self.gap3(x3).flatten(1))
        f4 = self.proj4(self.gap4(x4).flatten(1))

        fused = torch.cat([f1, f2, f3, f4], dim=1)  # ← Esse é o embedding final (shape: [B, 512])

        if return_embedding:
            return fused

        return self.classifier(fused)
# classifica com a f0 a f3 e Fusão de tds os embaddings
class CustomEfficientNetGAP5(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1, bottleneck_dim=256):
        super(CustomEfficientNetGAP5, self).__init__()

        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        features = list(base.features.children())

        self.first_conv = features[0]  # camada conv inicial separada
        self.stage1 = nn.Sequential(*features[1:2])
        self.stage2 = nn.Sequential(*features[2:4])
        self.stage3 = nn.Sequential(*features[4:6])
        self.stage4 = nn.Sequential(*features[6:])

        self.gap0 = nn.AdaptiveAvgPool2d(1)
        self.gap1 = nn.AdaptiveAvgPool2d(1)
        self.gap2 = nn.AdaptiveAvgPool2d(1)
        self.gap3 = nn.AdaptiveAvgPool2d(1)
        self.gap4 = nn.AdaptiveAvgPool2d(1)

        TAM = 128
        self.proj0 = nn.Linear(32, TAM)      # canais da conv inicial
        self.proj1 = nn.Linear(16, TAM)
        self.proj2 = nn.Linear(40, TAM)
        self.proj3 = nn.Linear(112, TAM)
        self.proj4 = nn.Linear(1280, TAM)

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(TAM * 5, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x, return_embedding=False):
        x0 = self.first_conv(x)
        x1 = self.stage1(x0)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)

        f0 = self.proj0(self.gap0(x0).flatten(1))
        f1 = self.proj1(self.gap1(x1).flatten(1))
        f2 = self.proj2(self.gap2(x2).flatten(1))
        f3 = self.proj3(self.gap3(x3).flatten(1))
        f4 = self.proj4(self.gap4(x4).flatten(1))

        fused = torch.cat([f0, f1, f2, f3, f4], dim=1)
        out = self.classifier(fused)

        if return_embedding:
            return out, {"f0": f0, "f1": f1, "f2": f2, "f3": f3, "f4": f4, "fused": fused}
            
        return out

class CustomEfficientNetGAP2(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1,bottleneck_dim=256):
        super(CustomEfficientNetGAP2, self).__init__()

        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        features = list(base.features.children())

        self.first_conv = features[0]
        self.stage1 = nn.Sequential(*features[1:2])
        self.stage2 = nn.Sequential(*features[2:4])
        self.stage3 = nn.Sequential(*features[4:6])
        self.stage4 = nn.Sequential(*features[6:])

        self.gap3 = nn.AdaptiveAvgPool2d(1)
        self.gap4 = nn.AdaptiveAvgPool2d(1)

        TAM = 640
        self.proj3 = nn.Linear(112, TAM)
        self.proj4 = nn.Linear(1280, TAM)

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
           # nn.Linear(TAM * 2, 1280),
            #nn.ReLU(),
            nn.Linear(1280, num_classes)
        )
 
    def forward(self, x, return_embedding=False):
        x0 = self.first_conv(x)
        x1 = self.stage1(x0)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)

        f3 = self.proj3(self.gap3(x3).flatten(1))
        f4 = self.proj4(self.gap4(x4).flatten(1))

        fused = torch.cat([f3, f4], dim=1)
        out = self.classifier(fused)

        if return_embedding:
            return out, {"f3": f3, "f4": f4, "fused": fused}

        return out

class CustomEfficientNetGAP2_1024(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1,bottleneck_dim=256):
        super(CustomEfficientNetGAP2_1024, self).__init__()

        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        features = list(base.features.children())

        self.first_conv = features[0]
        self.stage1 = nn.Sequential(*features[1:2])
        self.stage2 = nn.Sequential(*features[2:4])
        self.stage3 = nn.Sequential(*features[4:6])
        self.stage4 = nn.Sequential(*features[6:])

        self.gap3 = nn.AdaptiveAvgPool2d(1)
        self.gap4 = nn.AdaptiveAvgPool2d(1)

        self.proj3 = nn.Linear(112, 112)
        self.proj4 = nn.Linear(1280, 1280)

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(1392, 1024),
            nn.ReLU(),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x, return_embedding=False):
        x0 = self.first_conv(x)
        x1 = self.stage1(x0)
        x2 = self.stage2(x1)
        x3 = self.stage3(x2)
        x4 = self.stage4(x3)

        f3 = self.proj3(self.gap3(x3).flatten(1))
        f4 = self.proj4(self.gap4(x4).flatten(1))

        fused = torch.cat([f3, f4], dim=1)
        out = self.classifier(fused)
        return out    

class CustomEfficientNetb4(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1, bottleneck_dim=None):
        super(CustomEfficientNetb4, self).__init__()
        # Corrigido: usar efficientnet_b4 com pesos apropriados
        self.model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)

        # Guardar a dimensão do embedding
        self.embedding_dim = self.model.classifier[1].in_features

        # Substituir o classificador final
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.embedding_dim, num_classes)
        )

    def forward(self, x, return_embedding=False):
        # Extrair features convolucionais
        x = self.model.features(x)
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)  # Vetor de embedding

        if return_embedding:
            return x

        x = self.model.classifier(x)
        return x

class CustomEfficientNet1024(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomEfficientNet1024, self).__init__()
        self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        # Remove a camada final (classificador)
        in_features = self.model.classifier[1].in_features  # normalmente 1280
        # Define um novo classificador com camada intermediária de 1024 neurônios
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1024),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(1024, num_classes)
        )
    def forward(self, x):
        return self.model(x) 

class CustomEfficientNet512(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomEfficientNet512, self).__init__()
        
        # Carrega o modelo EfficientNet-B0 pré-treinado
        self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        # Remove a camada final (classificador)
        in_features = self.model.classifier[1].in_features  # normalmente 1280
        
        # Define um novo classificador com camada intermediária de 512 neurônios
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )
    def forward(self, x):
        return self.model(x) 

class CustomEfficientNet256(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomEfficientNet256, self).__init__()
        
        # Carrega o modelo EfficientNet-B0 pré-treinado
        self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        # Remove a camada final (classificador)
        in_features = self.model.classifier[1].in_features  # normalmente 1280
        
        # Define um novo classificador com camada intermediária de 512 neurônios
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.model(x) 

# ---------------- CBAM -------------------
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.fc1 = nn.Linear(in_channels, in_channels // reduction, bias=False)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels, bias=False)

    def forward(self, x):
        b, c, h, w = x.size()
        avg_pool = torch.mean(x, dim=(2, 3))
        max_pool = torch.amax(x, dim=(2, 3))

        avg_out = self.fc2(F.relu(self.fc1(avg_pool)))
        max_out = self.fc2(F.relu(self.fc1(max_pool)))

        scale = torch.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * scale


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        scale = torch.sigmoid(self.conv(concat))
        return x * scale


class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


# ---------------- EfficientNet + CBAM + MLP (uma camada) -------------------
class EfficientNetCBAM_MLP_Simple(nn.Module):
    def __init__(self, num_classes=8, dropout=0.3):
        super().__init__()

        # Carrega EfficientNet pré-treinado
        base = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = base.features  # Extrator de features

        # Atenção CBAM
        self.cbam = CBAM(in_channels=1280)

        # Pooling Global
        self.gap = nn.AdaptiveAvgPool2d(1)

        # MLP com uma única camada (Linear + Dropout opcional)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(1280, num_classes)
        )

    def forward(self, x, return_embedding=False):
        x = self.features(x)      # Backbone EfficientNet (B, 1280, H, W)
        x = self.cbam(x)          # Atenção CBAM
        x = self.gap(x)           # GAP (B, 1280, 1, 1)
        x = x.flatten(1)          # (B, 1280)
        embedding = x             # Embedding final
        out = self.classifier(x)  # Classificação

        if return_embedding:
            return out, embedding

        return out

class EfficientNetV2SClassifier(nn.Module):
   
    def __init__(self, num_classes=8, dropout=0.5, pretrained=True, ):
       
        super(EfficientNetV2SClassifier, self).__init__()
        
        # 1. Carrega o modelo base EfficientNetV2-S
        if pretrained:
            print("Carregando EfficientNetV2-S com pesos pré-treinados no ImageNet.")
            # Forma moderna de carregar pesos
            self.model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        else:
            print("Carregando EfficientNetV2-S sem pesos pré-treinados.")
            self.model = models.efficientnet_v2_s(weights=None)

        num_ftrs = self.model.classifier[-1].in_features
        # Define um novo classificador com camada intermediária de 512 neurônios
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True), # Dropout 0.5
            nn.Linear(num_ftrs, num_classes)         # Nova camada Linear para 8 classes
        )
      


    def forward(self, x):
        """
        Define a passagem forward (previsão) do modelo.
        """
        return self.model(x)


class EfficientNetV2SClassifier_512(nn.Module):
   
    def __init__(self, num_classes=8, dropout=0.5, pretrained=True, ):
       
        super(EfficientNetV2SClassifier_512, self).__init__()
        
        # 1. Carrega o modelo base EfficientNetV2-S
        if pretrained:
            print("Carregando EfficientNetV2-S com pesos pré-treinados no ImageNet.")
            # Forma moderna de carregar pesos
            self.model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        else:
            print("Carregando EfficientNetV2-S sem pesos pré-treinados.")
            self.model = models.efficientnet_v2_s(weights=None)

        num_ftrs = self.model.classifier[-1].in_features
        # Define um novo classificador com camada intermediária de 512 neurônios
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )
    

    def forward(self, x):
        """
        Define a passagem forward (previsão) do modelo.
        """
        return self.model(x)
    
class EfficientNetV2SClassifier_256(nn.Module):
   
    def __init__(self, num_classes=8, dropout=0.5, pretrained=True, ):
       
        super(EfficientNetV2SClassifier_256, self).__init__()
        
        # 1. Carrega o modelo base EfficientNetV2-S
        if pretrained:
            print("Carregando EfficientNetV2-S com pesos pré-treinados no ImageNet.")
            # Forma moderna de carregar pesos
            self.model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        else:
            print("Carregando EfficientNetV2-S sem pesos pré-treinados.")
            self.model = models.efficientnet_v2_s(weights=None)

        num_ftrs = self.model.classifier[-1].in_features
        # Define um novo classificador com camada intermediária de 512 neurônios
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(num_ftrs, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )
    

    def forward(self, x):
        """
        Define a passagem forward (previsão) do modelo.
        """
        return self.model(x)
    


class EfficientNetB2Base(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1, pretrained=True):
        super(EfficientNetB2Base, self).__init__()

        # Carrega EfficientNet-B2
        if pretrained:
            base = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
        else:
            base = models.efficientnet_b2(weights=None)

        # Número de features do classificador original
        in_features = base.classifier[1].in_features

        # Substitui o classificador final com Dropout e camada Linear
        base.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes)
        )

        # Armazena o modelo completo
        self.model = base

    def forward(self, x):
        return self.model(x)


# === 1) EfficientNet-B2 com 512 neurônios intermediários ===
class EfficientNetB2_512(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1, pretrained=True):
        super(EfficientNetB2_512, self).__init__()

        # Carrega EfficientNet-B2
        if pretrained:
            base = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
        else:
            base = models.efficientnet_b2(weights=None)

        # Número de features do classificador original
        in_features = base.classifier[1].in_features

        # Novo classificador com camada intermediária de 512 neurônios
        base.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )

        self.model = base

    def forward(self, x):
        return self.model(x)


# === 2) EfficientNet-B2 com 256 neurônios intermediários ===
class EfficientNetB2_256(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1, pretrained=True):
        super(EfficientNetB2_256, self).__init__()

        # Carrega EfficientNet-B2
        if pretrained:
            base = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
        else:
            base = models.efficientnet_b2(weights=None)

        # Número de features do classificador original
        in_features = base.classifier[1].in_features

        # Novo classificador com camada intermediária de 256 neurônios
        base.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

        self.model = base

    def forward(self, x):
        return self.model(x)


