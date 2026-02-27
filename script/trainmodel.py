#trainmodel
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from transformers import ViTModel, ViTConfig
from efficientnet_pytorch import EfficientNet
from modelos.resnet import CustomResNet101_512emb

class CustomViT(nn.Module):
    def __init__(self, num_classes=9):
        super(CustomViT, self).__init__()
        config = ViTConfig.from_pretrained('google/vit-base-patch16-224-in21k')
        self.vit  = ViTModel.from_pretrained('google/vit-base-patch16-224-in21k', config=config)

        self.dropout = nn.Dropout(p=0.3)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        outputs = self.vit(x)
        x = outputs.last_hidden_state

        x = self.dropout(x[:, 0])  
        out = self.fc(x)
        return out
    
 
class CustomViTN(nn.Module):
    def __init__(self, num_classes=8, dropout=0.3, hidden_mlp=512):
        super(CustomViTN, self).__init__()

        # Configuração e backbone pré-treinado
        config = ViTConfig.from_pretrained(
            'google/vit-base-patch16-224-in21k'
        )
        self.vit = ViTModel.from_pretrained(
            'google/vit-base-patch16-224-in21k',
            config=config
        )

        # Dimensão de saída do ViT base é 768
        vit_hidden_size = config.hidden_size  # 768

        # Camada MLP adicional (opcional)
        self.mlp = nn.Sequential(
            nn.Linear(vit_hidden_size, hidden_mlp),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Camada de saída para classificação
        self.classifier = nn.Linear(hidden_mlp, num_classes)

    def forward(self, x):
        # Passa pela base ViT
        outputs = self.vit(x)

        # Usa o pooler_output (representação do token [CLS])
        x = outputs.pooler_output  # shape: (batch_size, 768)

        # Passa pelo MLP + dropout
        x = self.mlp(x)

        # Classificação
        logits = self.classifier(x)

        return logits


class CustomVGG16(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomVGG16, self).__init__()
        self.model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)

        # Altere apenas o Dropout e a última camada
        self.model.classifier[2] = nn.Dropout(p=dropout)  # Dropout após ReLU
        self.model.classifier[5] = nn.Dropout(p=dropout)  # Outro Dropout
        self.model.classifier[6] = nn.Linear(4096, num_classes)

    def forward(self, x):
        return self.model(x)

# VGG19
class CustomVGG19(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomVGG19, self).__init__()
        self.model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        self.model.classifier[0] = nn.Dropout(p=dropout)
        self.model.classifier[6] = nn.Linear(4096, num_classes)

    def forward(self, x):
        return self.model(x)

# GoogleNet
class CustomGoogleNet(nn.Module):
    def __init__(self, num_classes=8):
        super(CustomGoogleNet, self).__init__()
        self.model = models.googlenet(weights=models.GoogLeNet_Weights.IMAGENET1K_V1, aux_logits=False)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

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

# ResNet-101
class CustomResNet101(nn.Module):
    def __init__(self, num_classes=8):
        super(CustomResNet101, self).__init__()
        self.model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

    def forward(self, x):
        return self.model(x)
    
 

# MobileNetV2
class CustomMobileNetV2(nn.Module):
    def __init__(self, num_classes=8, dropout=0.2):
        super(CustomMobileNetV2, self).__init__()
        self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        self.model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.model.classifier[1].in_features, 256),  # Dense Layer 1 (best = 256)
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 512),  # Dense Layer 2 (best = 512)
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)

# MobileNetV3
class CustomMobileNetV3(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomMobileNetV3, self).__init__()
        self.model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        self.model.classifier[2] = nn.Dropout(p=dropout)
        # Substituir a última camada fully-connected
        in_features = self.model.classifier[3].in_features
        self.model.classifier[3] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


class CustomMobileNetV3_512(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomMobileNetV3_512, self).__init__()
        self.model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)

        # Redefinir o classifier com 512 neurônios intermediários
        self.model.classifier = nn.Sequential(
            nn.Linear(960, 512),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.model(x)


class CustomMobileNetV3_1024(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomMobileNetV3_1024, self).__init__()
        self.model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)

        # Redefinir o classifier com 512 neurônios intermediários
        self.model.classifier = nn.Sequential(
            nn.Linear(960, 1024),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        return self.model(x)
    



class CustomMobileNetV3_256(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomMobileNetV3_256, self).__init__()
        self.model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)

        # Redefinir o classifier com 512 neurônios intermediários
        self.model.classifier = nn.Sequential(
            nn.Linear(960, 256),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.model(x)

# AlexNet
class CustomAlexNet(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomAlexNet, self).__init__()
        self.model = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
        self.model.classifier[0] = nn.Dropout(p=dropout)
        self.model.classifier[6] = nn.Linear(4096, num_classes)

    def forward(self, x):
        return self.model(x)

class CustomXceptionNet(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1):
        super(CustomXceptionNet, self).__init__()
        self.model = timm.create_model('legacy_xception', pretrained=True)
        
        # Substitui o classificador original
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes))
        
    def forward(self, x):
        return self.model(x)  

def load_checkpoint_resnet(old_ckpt_path, model):
    old_ckpt = torch.load(old_ckpt_path)
    new_state = model.state_dict()

    mapped_state = {}

    for k in old_ckpt.keys():
        # Mapeia backbone diretamente
        if k.startswith('backbone'):
            mapped_state[k] = old_ckpt[k]

        # A camada Linear(2048→512) estava em classifier.1 → agora está em embedding.1
        elif k.startswith('classifier.1'):
            new_k = k.replace('classifier.1', 'embedding.1')
            mapped_state[new_k] = old_ckpt[k]

        # A FC final (512→8) estava em classifier.4 → agora está em classifier.1
        elif k.startswith('classifier.4'):
            new_k = k.replace('classifier.4', 'classifier.1')
            mapped_state[new_k] = old_ckpt[k]

        else:
            print(f"Ignored key: {k}")

    new_state.update(mapped_state)
    model.load_state_dict(new_state)
    print('✔️ Checkpoint carregado com remapeamento')

class FeatureFusionModelSimplified(nn.Module):
    def __init__(self, 
                 num_classes=8, 
                 dropout=0.3,
                 resnet_ckpt='resnet_best.pth',
                 effnet_ckpt='efficientnet_best.pth',
                 vit_ckpt='vit_best.pth'):
        
        super(FeatureFusionModelSimplified, self).__init__()

        # ==========================
        # 🔵 ResNet101 (já com saída 512 na sua classe)
        self.resnet = CustomResNet101_512emb(num_classes=num_classes, dropout=dropout)
        #self.resnet.load_state_dict(torch.load(resnet_ckpt))
        load_checkpoint_resnet(resnet_ckpt, self.resnet)
        # ==========================
        # 🟢 EfficientNet-B0 (natural)
        self.effnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.effnet.classifier = nn.Identity()  # remove FC
        self.eff_proj = nn.Linear(1280, 512)    # projeção para 512
 
        # ==========================
        # 🟠 ViT (com saída 512 na sua classe)
        self.vit = CustomViTN(num_classes=num_classes, dropout=0.3, hidden_mlp=512)
        self.vit.load_state_dict(torch.load(vit_ckpt))

        # ==========================
        # 🔥 Classificador final
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(512 * 3, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # --------------------------
        # 🔵 ResNet output (B, 512)
        res_emb = self.resnet(x, return_embedding=True)
            

        # --------------------------
        # 🟢 EfficientNet output (B, 512)
        eff_features = self.effnet.features(x) 
        eff_emb = self.effnet.avgpool(eff_features)  # (B, 1280, 1, 1)
        eff_emb = eff_emb.view(eff_emb.size(0), -1)  # (B, 1280)
        eff_emb = self.eff_proj(eff_emb)             # (B, 512)

        # --------------------------
        # 🟠 ViT output (B, 512)
        vit_outputs = self.vit.vit(x)                # Backbone ViT
        vit_emb = vit_outputs.pooler_output          # (B, 768) → CLS Token
        vit_emb = self.vit.mlp(vit_emb)              # (B, 512)
        
        print("resNet:", res_emb.shape)
        print("EffNet:", eff_emb.shape)
        print("ViT:", vit_emb.shape)
                # --------------------------
        # 🔗 Fusão dos embeddings
        combined = torch.cat([res_emb, eff_emb, vit_emb], dim=1)  # (B, 1536)
        print("Combined:", combined.shape)

        # 🔥 Classificação final
        output = self.classifier(combined)

        return output
 


class FeatureFusionEfficientNetFolds(nn.Module):
    def __init__(self, effnet_ckpts: list, num_classes=8, dropout=0.3):
        super(FeatureFusionEfficientNetFolds, self).__init__()

        self.num_folds = len(effnet_ckpts)

        # ================================
        # 🟢 Lista de EfficientNet-B0 por fold
        self.effnets = nn.ModuleList([
            models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
            for _ in range(self.num_folds)
        ])

        # ================================
        # 🔥 Carregar os checkpoints
        for i in range(self.num_folds):
            self.effnets[i].classifier = nn.Identity()  # Remove a FC final
            self.effnets[i].load_state_dict(torch.load(effnet_ckpts[i]))

        # ================================
        # 🔥 Classificador final (igual ao padrão da EfficientNet)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(1280, num_classes)  # 🔥 Classificação direta no vetor 1280
        )

    def forward(self, x):
        eff_embeddings = []

        # 🔗 Extrair embedding de cada fold
        for i in range(self.num_folds):
            eff_features = self.effnets[i].features(x)
            eff_emb = self.effnets[i].avgpool(eff_features)  # (B, 1280, 1, 1)
            eff_emb = eff_emb.view(eff_emb.size(0), -1)      # (B, 1280)
            eff_embeddings.append(eff_emb)

        # 🔗 Média dos embeddings dos folds
        eff_emb = torch.stack(eff_embeddings, dim=0).mean(dim=0)  # (B, 1280)

        print("EffNet Fusion:", eff_emb.shape)

        # 🔥 Classificação final
        output = self.classifier(eff_emb)

        return output


class RegNetY400MFBase(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1, pretrained=True):
        super(RegNetY400MFBase, self).__init__()

        # Carrega RegNetY-400MF
        if pretrained:
            base = models.regnet_y_400mf(weights=models.RegNet_Y_400MF_Weights.DEFAULT)
        else:
            base = models.regnet_y_400mf(weights=None)

        # Número de features do classificador original
        in_features = base.fc.in_features

        # Substitui o classificador final com Dropout e Linear
        base.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

        # Armazena o modelo completo
        self.model = base

    def forward(self, x):
        return self.model(x)
    
class RegNetY800MFBase(nn.Module):
    def __init__(self, num_classes=8, dropout=0.1, pretrained=True):
        super(RegNetY800MFBase, self).__init__()

        # Carrega RegNetY-800MF
        if pretrained:
            base = models.regnet_y_800mf(weights=models.RegNet_Y_800MF_Weights.DEFAULT)
        else:
            base = models.regnet_y_800mf(weights=None)

        # Número de features do classificador original
        in_features = base.fc.in_features

        # Substitui o classificador final por Dropout + Linear
        base.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

        # Armazena o modelo completo
        self.model = base

    def forward(self, x):
        return self.model(x)
 

   