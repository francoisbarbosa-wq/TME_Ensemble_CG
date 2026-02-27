 
import torch
import torch.nn as nn
import torchvision.models as models


class DenseNet121Base(nn.Module):
    def __init__(self, num_classes=4, dropout=0.1, pretrained=True):
        super(DenseNet121Base, self).__init__()

        # Carrega DenseNet-121
        if pretrained:
            base = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        else:
            base = models.densenet121(weights=None)

        # Substitui o classificador final para o número desejado de classes
        in_features = base.classifier.in_features
        base.classifier = nn.Linear(in_features, num_classes)

        # Armazena o modelo completo
        self.model = base

    def forward(self, x):
        return self.model(x)

class DenseNet121(nn.Module):
    def __init__(self, num_classes=4, dropout=0.1, pretrained=True):
        super(DenseNet121Base, self).__init__()

        # Carrega DenseNet-121
        if pretrained:
            base = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        else:
            base = models.densenet121(weights=None)

        # Número de features de entrada do classificador original
        in_features = base.classifier.in_features

        # Substitui o classificador original com Dropout
        base.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

        # Armazena o modelo completo
        self.model = base

    def forward(self, x):
        return self.model(x)
    

class DenseNet161Classifier(nn.Module):
    
    def __init__(self, num_classes=8, dropout=0.5, pretrained=True):
        
        super(DenseNet161Classifier, self).__init__()

        # 1. Carrega o modelo base DenseNet-161
        if pretrained:
            print("Carregando DenseNet-161 com pesos pré-treinados no ImageNet.")
            self.model = models.densenet161(weights=models.DenseNet161_Weights.IMAGENET1K_V1)
        else:
            print("Carregando DenseNet-161 sem pesos pré-treinados.")
            self.model = models.densenet161(weights=None)

        # 3. Substitui a camada classificadora final
        num_ftrs = self.model.classifier.in_features
        
        # Cria um novo classificador com Dropout e a camada Linear
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout), # <- Novo Dropout layer
            nn.Linear(num_ftrs, num_classes)
        )
        
    def forward(self, x):
      
        return self.model(x)

class CustomDenseNet201(nn.Module):
    def __init__(self, num_classes=8):
        super(CustomDenseNet201, self).__init__()
        self.model = models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1)
        num_features = self.model.classifier.in_features
        self.model.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.model(x)

class DenseNet201_512(nn.Module):
    def __init__(self, num_classes=8, dropout=0.3):
        super(DenseNet201_512, self).__init__()
        base = models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1)
        num_features = base.classifier.in_features

        # Novo classificador
        base.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )

        self.model = base

    def forward(self, x):
        return self.model(x)
    
class DenseNet201_256(nn.Module):
    def __init__(self, num_classes=8, dropout=0.3):
        super(DenseNet201_256, self).__init__()
        base = models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1)
        num_features = base.classifier.in_features

        # Novo classificador
        base.classifier = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

        self.model = base

    def forward(self, x):
        return self.model(x)
class DenseNet121_512(nn.Module):
    def __init__(self, num_classes=4, dropout=0.1, pretrained=True):
        super(DenseNet121_512, self).__init__()

        # Carrega DenseNet-121
        if pretrained:
            base = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        else:
            base = models.densenet121(weights=None)

        in_features = base.classifier.in_features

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


# === 2) DenseNet121 com 256 neurônios intermediários ===
class DenseNet121_256(nn.Module):
    def __init__(self, num_classes=4, dropout=0.1, pretrained=True):
        super(DenseNet121_256, self).__init__()

        # Carrega DenseNet-121
        if pretrained:
            base = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)
        else:
            base = models.densenet121(weights=None)

        in_features = base.classifier.in_features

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