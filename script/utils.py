#utils
import os
import re
import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix,recall_score,precision_score
from scipy.special import softmax
from tqdm import tqdm
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import pandas as pd
import pickle
from modelos import densenet
from torch.amp import autocast, GradScaler
import torch.nn.functional as F
 
def get_train_transforms():
    p=0.3
    return A.Compose([
       # A.Resize(260, 260),

        #A.SquareSymmetry(p=0.5),
        #A.Rotate(limit=45, p=p, border_mode=cv2.BORDER_REFLECT),
        A.SquareSymmetry(p=0.5),
        
        A.Affine(scale=(0.8, 1.2),
                 translate_percent={"x": (-0.2, 0.2), "y": (-0.2, 0.2)},
                 rotate=(-45, 45),
                 border_mode=cv2.BORDER_REFLECT,
                 p=p),
        A.RandomToneCurve(
                            scale=0.1,
                            per_channel=True,
                            p=p
                        ),
        A.RandomGridShuffle(grid=(5, 7), p=p),
        ToTensorV2()
    ])

 

def get_transforms():
    """
    Returns image transform with CLAHE, resize, normalization and tensor conversion.
    """

    return A.Compose([
        #A.Resize(260, 260),
        #A.CLAHE(clip_limit=2.0, p=1),
        # A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),

    ])

def select_model(model_name, num_classes=8, pretrained=True, dropout=0.1, bottleneck_dim=256):
    """
    Select a model based on its name.
    """
    # --------------------------------------------------------------------------#
    #                                  EFFICIENTNET                             # 
    # --------------------------------------------------------------------------#
   
    if model_name == 'efficientnet_lou':
        from modelos.efficientnet import CustomEfficientNetLou
        return CustomEfficientNetLou(num_classes=num_classes )
    if model_name == 'efficientnet_base':
        from modelos.efficientnet import CustomEfficientNet
        return CustomEfficientNet(num_classes=num_classes,dropout=dropout)
    elif model_name == 'efficientnet':
        from modelos.efficientnet import CustomEfficientNetNatural
        return CustomEfficientNetNatural(num_classes=num_classes,dropout=dropout,bottleneck_dim=bottleneck_dim)
    elif model_name == 'efficientnet_emb':
        from modelos.efficientnet import CustomEfficientNetEmb
        return CustomEfficientNetEmb(num_classes=num_classes,dropout=dropout,bottleneck_dim=bottleneck_dim)
    elif model_name == 'efficientnetGAP':
        from modelos.efficientnet import CustomEfficientNetGAP
        return CustomEfficientNetGAP(num_classes=num_classes,dropout=dropout,bottleneck_dim=bottleneck_dim)
    elif model_name == 'efficientnetGAP5':
        from modelos.efficientnet import CustomEfficientNetGAP5
        return CustomEfficientNetGAP5(num_classes=num_classes,dropout=dropout,bottleneck_dim=bottleneck_dim)
    elif model_name == 'efficientnetGAP2':
        from modelos.efficientnet import CustomEfficientNetGAP2
        return CustomEfficientNetGAP2(num_classes=num_classes,dropout=dropout,bottleneck_dim=bottleneck_dim)
    elif model_name == 'efficientnetGAP2_1024':
        from modelos.efficientnet import CustomEfficientNetGAP2_1024
        return CustomEfficientNetGAP2_1024(num_classes=num_classes,dropout=dropout,bottleneck_dim=bottleneck_dim)
    elif model_name == 'efficientnetb4':
        from modelos.efficientnet import CustomEfficientNetb4
        return CustomEfficientNetb4(num_classes=num_classes,dropout=dropout,bottleneck_dim=bottleneck_dim)
    elif model_name == 'efficientnetCBAM_MLP':
        from modelos.efficientnet import EfficientNetCBAM_MLP_Simple
        return EfficientNetCBAM_MLP_Simple(num_classes=num_classes,dropout=dropout)
    elif model_name == 'efficientnet_1024':
        from modelos.efficientnet import CustomEfficientNet1024
        return CustomEfficientNet1024(num_classes=num_classes,dropout=dropout)
    elif model_name == 'efficientnet_512':
        from modelos.efficientnet import CustomEfficientNet512
        return CustomEfficientNet512(num_classes=num_classes,dropout=dropout)
    elif model_name == 'efficientnet_256':
        from modelos.efficientnet import CustomEfficientNet256
        return CustomEfficientNet256(num_classes=num_classes,dropout=dropout)
    elif model_name == 'efficientnetv2':
        from modelos.efficientnet import EfficientNetV2SClassifier
        return EfficientNetV2SClassifier(num_classes=num_classes,dropout=dropout)
    elif model_name == 'efficientnetv2_512':
        from modelos.efficientnet import EfficientNetV2SClassifier_512
        return EfficientNetV2SClassifier_512(num_classes=num_classes,dropout=dropout)
    elif model_name == 'efficientnetv2_256':
        from modelos.efficientnet import EfficientNetV2SClassifier_256
        return EfficientNetV2SClassifier_256(num_classes=num_classes,dropout=dropout)
    
    elif model_name == 'efficientnet_b2':
        from modelos.efficientnet import EfficientNetB2Base
        return EfficientNetB2Base(num_classes=num_classes,dropout=dropout)
    elif model_name == 'efficientnet_b2_512':
        from modelos.efficientnet import EfficientNetB2_512
        return EfficientNetB2_512(num_classes=num_classes,dropout=dropout)
    elif model_name == 'efficientnet_b2_256':
        from modelos.efficientnet import EfficientNetB2_256
        return EfficientNetB2_256(num_classes=num_classes,dropout=dropout)


    
    # --------------------------------------------------------------------------#
    #                                  RESNET                                   # 
    # --------------------------------------------------------------------------#
    
    elif model_name == 'resnet101':
        from modelos.resnet import CustomResNet101
        return CustomResNet101(num_classes=num_classes)
    elif model_name == 'resnet101_1024':
        from modelos.resnet import CustomResNet101_1024
        return CustomResNet101_1024(num_classes=num_classes)
    elif model_name == 'resnet101_512':
        from modelos.resnet import CustomResNet101_512
        return CustomResNet101_512(num_classes=num_classes)
    elif model_name == 'resnet101_256':
        from modelos.resnet import CustomResNet101_256
        return CustomResNet101_256(num_classes=num_classes)
    elif model_name == 'resnet50cong':
        from modelos.resnet import CustomResNet50WithFrozenBackbone
        return CustomResNet50WithFrozenBackbone(num_classes=num_classes)
    elif model_name == 'resnet18_512':
        from modelos.resnet import ResNet18_512
        return ResNet18_512(num_classes=num_classes,dropout=dropout)
    elif model_name == 'resnet18_256':
        from modelos.resnet import  ResNet18_256
        return ResNet18_256(num_classes=num_classes,dropout=dropout)                           
    
    elif model_name == 'resnet18':
        from modelos.resnet import CustomResNet18
        return CustomResNet18(num_classes=num_classes)
    


    elif model_name == 'resnet34':
        from trainmodel import CustomResNet34
        return CustomResNet34(num_classes=num_classes)
    
    elif model_name == 'resnet50':
        from trainmodel import CustomResNet50
        return CustomResNet50(num_classes=num_classes)
    
    # --------------------------------------------------------------------------#
    #                                  DENSENET                                 # 
    # --------------------------------------------------------------------------#
    
    elif model_name == 'densenet121':
        from modelos.densenet import DenseNet121Base
        return DenseNet121Base(num_classes=num_classes, dropout=dropout)   
    elif model_name == 'densenet161':
        from modelos.densenet import DenseNet161Classifier
        return DenseNet161Classifier(num_classes=num_classes)   
    elif model_name == 'densenet201':
        from modelos.densenet import CustomDenseNet201
        return CustomDenseNet201(num_classes=num_classes )
    elif model_name == 'densenet201_512':
        from modelos.densenet import DenseNet201_512
        return DenseNet201_512(num_classes=num_classes,dropout=dropout)
       
    elif model_name == 'densenet201_256':
        from modelos.densenet import DenseNet201_256
        return DenseNet201_256(num_classes=num_classes,dropout=dropout)   
    
    elif model_name == 'densenet121_512':
        from modelos.densenet import DenseNet121_512
        return DenseNet121_512(num_classes=num_classes, dropout=dropout)   
    elif model_name == 'densenet121_256':
        from modelos.densenet import DenseNet121_256
        return DenseNet121_256(num_classes=num_classes, dropout=dropout)   
    
    # --------------------------------------------------------------------------#
    #                                  vgg                                      # 
    # --------------------------------------------------------------------------#
    elif model_name == 'vgg16':
        from trainmodel import CustomVGG16
        return CustomVGG16(num_classes=num_classes, dropout=dropout)
    
    elif model_name == 'vgg19':
        from trainmodel import CustomVGG19
        return CustomVGG19(num_classes=num_classes, dropout=dropout)
    
    elif model_name == 'googlenet':
        from trainmodel import CustomGoogleNet
        return CustomGoogleNet(num_classes=num_classes)
    
    # --------------------------------------------------------------------------#
    #                                  MOBILENET                                # 
    # --------------------------------------------------------------------------#
    
    elif model_name == 'mobilenetv2':
        from trainmodel import CustomMobileNetV2
        return CustomMobileNetV2(num_classes=num_classes, dropout=dropout)
    
    elif model_name == 'mobilenetv3':
        from trainmodel import CustomMobileNetV3
        return CustomMobileNetV3(num_classes=num_classes, dropout=dropout)
    elif model_name == 'mobilenetv3_1024':
        from trainmodel import CustomMobileNetV3_1024
        return CustomMobileNetV3_1024(num_classes=num_classes, dropout=dropout)
    
    elif model_name == 'mobilenetv3_512':
        from trainmodel import CustomMobileNetV3_512
        return CustomMobileNetV3_512(num_classes=num_classes, dropout=dropout)
    elif model_name == 'mobilenetv3_256':
        from trainmodel import CustomMobileNetV3_256
        return CustomMobileNetV3_256(num_classes=num_classes, dropout=dropout)
    
    # --------------------------------------------------------------------------#
    #                                  OUTRAS                                   # 
    # --------------------------------------------------------------------------#
    elif model_name == 'vit':
        from trainmodel import CustomViTN
        return CustomViTN(num_classes=num_classes,dropout=dropout, hidden_mlp=512)
    
    elif model_name == 'alexnet':
        from trainmodel import CustomAlexNet
        return CustomAlexNet(num_classes=num_classes, dropout=dropout)
    elif model_name == 'xceptionnet':
        from trainmodel import CustomXceptionNet
        return CustomXceptionNet(num_classes=num_classes, dropout=dropout)
    
    elif model_name == 'Feature':
        from trainmodel import FeatureFusionModelSimplified
        return FeatureFusionModelSimplified(num_classes=num_classes, dropout=dropout)
    
    elif model_name == 'RegNetY400MFBase':
        from trainmodel import RegNetY400MFBase
        return RegNetY400MFBase(num_classes=num_classes, dropout=dropout)
    elif model_name == 'RegNetY800MFBase':
        from trainmodel import RegNetY800MFBase
        return RegNetY800MFBase(num_classes=num_classes, dropout=dropout)
    
    
    else:
        raise ValueError("Invalid model name")


def train_epoch(model, train_loader, criterion, optimizer, device):
    
    model.train()
    train_loss, train_total = 0.0, 0
    train_preds, train_labels = [], []
    scaler = GradScaler("cuda")  # inicializa o GradScaler para mixed precision

    for inputs, labels in tqdm(train_loader):
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with autocast("cuda"):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

       
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Acumula métricas
        batch_size = labels.size(0)
        train_loss += loss.item() * batch_size
        train_total += batch_size

        # Transfere outputs para CPU e libera GPU
        train_preds.extend(outputs.detach().float().cpu().numpy())
        train_labels.extend(labels.detach().cpu().numpy())

        # Limpeza
        del inputs, labels, outputs, loss
        torch.cuda.empty_cache()

    torch.cuda.synchronize()  # garante finalização das operações na GPU
    return train_loss / train_total, train_preds, train_labels

def validate_epoch(model, val_loader, criterion, device):
    """
    Evaluate the model on the validation set.
    """
    model.eval()
    val_loss, val_total, val_preds, val_labels = 0, 0, [], []
    with torch.no_grad():
        for inputs, labels  in tqdm(val_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * inputs.size(0)
            val_total += labels.size(0)
            val_preds.extend(outputs.detach().cpu().numpy())
             
            val_labels.extend(labels.cpu().numpy())
        
    return val_loss / val_total, val_preds, val_labels

def evaluate_model(model, data_loader, device,num_classes):
    """
    Evaluate the performance of the model on a given dataset.
    """
    model.eval()  
    all_preds = []
    all_labels = []

    with torch.no_grad(): 
        for inputs, labels  in  tqdm(data_loader):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)

            all_preds.extend(outputs.detach().cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy, auc_score, f1, recall, precision = calculate_metrics(all_preds, all_labels, num_classes)
    return accuracy, auc_score, f1, recall, precision, all_preds, all_labels,

def calculate_metrics(predictions, labels,n_classes):
    """
    Calcula e retorna ACC, AUC, F1, Recall, Precision e matriz de confusão.
    """
    preds_softmax = softmax(np.array(predictions), axis=1)
    y_true = np.array(labels)
    y_pred = np.argmax(preds_softmax, axis=1)

    accuracy = accuracy_score(y_true, y_pred)

    # Tenta calcular AUC; retorna NaN se não for possível
    try:
        if n_classes == 2:
            # Pega apenas a probabilidade da classe positiva (índice 1)
            auc_score = roc_auc_score(y_true, preds_softmax[:, 1])
        else:
            auc_score = roc_auc_score(y_true, preds_softmax, multi_class='ovr', average='macro')
    except ValueError:
        auc_score = float('nan')

    f1 = f1_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    precision = precision_score(y_true, y_pred, average='macro')

   
    return accuracy, auc_score, f1, recall, precision

def report_metric(results, results_best_epoch, fold, time=None):
    (epoch, train_loss_best, train_acc_best, train_auc_best, train_f1_best, train_recall_best, train_prec_best, val_loss_best, val_acc_best, val_auc_best, val_f1_best, val_recall_best, val_prec_best) = results_best_epoch

    results.append({
            'fold': fold,
            'epoch': epoch,
            'train_loss': train_loss_best,
            'val_loss': val_loss_best,
            'train_accuracy': train_acc_best,
            'val_accuracy': val_acc_best,
            'train_auc': train_auc_best,
            'val_auc': val_auc_best,
            'train_f1': train_f1_best,
            'val_f1': val_f1_best,
            'train_recall': train_recall_best,
            'val_recall': val_recall_best,
            'train_precision': train_prec_best,
            'val_precision': val_prec_best,
            'time': time,
            
     })
    return results

def save_model(model, path):
    """
    Save the model to the specified path.
    """
    torch.save(model, path)

def make_dir(base_dir='results'):
    os.makedirs(base_dir, exist_ok=True)
    # Lista pastas existentes com padrão "experimento_XX"
    existentes = [d for d in os.listdir(base_dir) if re.match(r'^experimento_\d+$', d)]
    indices = [int(d.split('_')[1]) for d in existentes]

    # Calcula próximo número
    proximo = max(indices, default=0) + 1
    nome_novo = f"experimento_{proximo:02d}"

    # Caminho completo do novo experimento
    path_experimento = os.path.join(base_dir, nome_novo)

    # Cria subpastas
    os.makedirs(os.path.join(path_experimento, 'result_predict'), exist_ok=True)
    os.makedirs(os.path.join(path_experimento, 'models'), exist_ok=True)
    
    # Cria um arquivo readme.txt
    readme_path = os.path.join(path_experimento, 'readme.txt')
    with open(readme_path, 'w') as f:
        f.write(f"Este é o diretório de trabalho do {nome_novo}.\n")
        f.write("---------------------------------------------------.\n")

    print(f"[OK] Criado: {path_experimento}")
    return nome_novo

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params