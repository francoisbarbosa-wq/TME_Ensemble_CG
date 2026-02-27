#trainmodel
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from transformers import ViTModel, ViTConfig
from efficientnet_pytorch import EfficientNet
 


# ResNet-18
class CustomResNet18(nn.Module):
    def __init__(self, num_classes=8):
        super(CustomResNet18, self).__init__()
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)
 

# 🔹 Versão com 250 neurônios intermediários
class ResNet18_256(nn.Module):
    def __init__(self, num_classes=8,dropout=0.3):
        super(ResNet18_256, self).__init__()
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.model(x)


# 🔹 Versão com 512 neurônios intermediários
class ResNet18_512(nn.Module):
    def __init__(self, num_classes=8,dropout=0.3):
        super(ResNet18_512, self).__init__()
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)



# ResNet-34
class CustomResNet34(nn.Module):
    def __init__(self, num_classes=8):
        super(CustomResNet34, self).__init__()
        self.model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)

# ResNet-50
class CustomResNet50(nn.Module):
    def __init__(self, num_classes=8):
        super(CustomResNet50, self).__init__()
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)
 
 

class CustomResNet50WithFrozenBackbone(nn.Module):
    def __init__(self, num_classes=8):
        super(CustomResNet50WithFrozenBackbone, self).__init__()

        # Carrega a ResNet50 pré-treinada
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        # Congelar parâmetros do backbone
        for param in backbone.parameters():
            param.requires_grad = False

        # Extrair até o penúltimo bloco convolucional
        self.features = nn.Sequential(*list(backbone.children())[:-2])

        # Bloco adicional
        self.additional_block = nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=3, padding=1),  # mantém 7x7
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),           # 7x7 -> 3x3

            nn.Flatten(),

            nn.Dropout(0.2),

            nn.Linear(512 * 3 * 3, 4096),
            nn.ReLU(inplace=True),

            nn.Linear(4096, 2048),                           # FC com regularização
            nn.ReLU(inplace=True),

            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
        )

        # Camada final de classificação
        self.classifier = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.features(x)          # Saída [B, 2048, 7, 7]
        x = self.additional_block(x)  # Bloco adicional
        out = self.classifier(x)      # Saída final
        return out

# ResNet-101
class CustomResNet101(nn.Module):
    def __init__(self, num_classes=8):
        super(CustomResNet101, self).__init__()
        self.model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)
 # ResNet-101
class CustomResNet101(nn.Module):
    def __init__(self, num_classes=8):
        super(CustomResNet101, self).__init__()
        self.model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)
    
class CustomResNet101_1024(nn.Module):
    def __init__(self, num_classes=8, dropout=0.3):
        super(CustomResNet101_1024, self).__init__()

        # Carrega ResNet101 pré-treinado
        self.backbone = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)

        # Remove a FC original
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # Nova cabeça com menos neurônios
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1024),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)        # Extração de features (B, 2048)
        out = self.classifier(x)    # Classificação
        return out    
    
class CustomResNet101_512(nn.Module):
    def __init__(self, num_classes=8, dropout=0.3):
        super(CustomResNet101_512, self).__init__()

        # Carrega ResNet101 pré-treinado
        self.backbone = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)

        # Remove a FC original
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # Nova cabeça com menos neurônios
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)        # Extração de features (B, 2048)
        out = self.classifier(x)    # Classificação
        return out        
class CustomResNet101_512emb(nn.Module):
    def __init__(self, num_classes=8, dropout=0.3):
        super(CustomResNet101_512emb, self).__init__()

        self.backbone = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.embedding = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x, return_embedding=False):
        x = self.backbone(x)      # → (B, 2048)
        x = self.embedding(x)     # → (B, 512)

        if return_embedding:
            return x              # 🔥 Retorna embedding

        out = self.classifier(x)  # 🔥 Classificação final
        return out
class CustomResNet101_256(nn.Module):
    def __init__(self, num_classes=8, dropout=0.3):
        super(CustomResNet101_256, self).__init__()

        # Carrega ResNet101 pré-treinado
        self.backbone = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)

        # Remove a FC original
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        # Nova cabeça com menos neurônios
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)        # Extração de features (B, 2048)
        out = self.classifier(x)    # Classificação
        return out            