import torch
import os
import pandas as pd
from torch.utils.data import DataLoader
import utils
from data import CustomDataset
from collections import defaultdict
from tqdm import tqdm
import numpy as np
from torchvision import models
import glob
from scipy.special import softmax
from sklearn.metrics import roc_curve

def eval(model_type, test_csv,  num_classes=9, batch_size=128,  experimento=None, n_folds=8,dp=0.1,neo=256,label_mapping=None):
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    test_df = pd.read_csv(test_csv)
    transform = utils.get_transforms()
    test_dataset = CustomDataset(test_df, transform=transform,label_mapping=label_mapping )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    for fold in range(1, n_folds + 1):
        model_path = f'results/{experimento}/models/{model_type}_fold_{fold}.pth' #efficientnet_fold_metrics1  f'results/{experimento}/models/{model_type}_fold_{fold}.pth'
        model = utils.select_model(model_type, num_classes=num_classes,dropout=dp,bottleneck_dim=neo) 

        model.to(device)
        model.load_state_dict(torch.load(model_path))

        accuracy, auc_score, f1, recall, precision, all_preds, all_labels = utils.evaluate_model(model, test_loader, device,num_classes)
        print(f"Model: {model_type}, Fold {fold}: Accuracy = {accuracy:.4f}, AUC = {auc_score:.4f}, F1 Score = {f1:.4f}")
        test_df = pd.DataFrame({'test_label':all_labels,'test_preds':all_preds})
        test_df.to_csv(f'results/{experimento}/result_predict/{model_type}_test_fold_{fold}.csv', index=None)
        results.append({
            'Model': model_type,
            'Fold': fold,
            'Accuracy': accuracy,
            'AUC': auc_score,
            'F1 Score': f1,
            'Recall': recall,
            'Precision': precision
        })

    results_df = pd.DataFrame(results)
    # Calcular a média das métricas (exceto 'Model' e 'Fold')
    mean_row = results_df.drop(columns=['Model', 'Fold']).mean()
    mean_row['Model'] = model_type
    mean_row['Fold'] = 'Mean'

    # Adicionar a linha ao DataFrame
    results_df = pd.concat([results_df, pd.DataFrame([mean_row])], ignore_index=True)
    results_df.to_csv(f'results/{experimento}/{model_type}_evaluation_results2.csv', index=False)

    # Atualizar medias_finais.csv com esta nova média
    medias_path = 'results/medias_finais.csv'
    # Criar dicionário com as colunas de interesse
    nova_media = {'Experimento': experimento, 'Model': model_type}
    nova_media.update(mean_row.drop(labels=['Model', 'Fold']).to_dict())
    
    if os.path.exists(medias_path):
        df_medias = pd.read_csv(medias_path)
        df_medias = pd.concat([df_medias, pd.DataFrame([nova_media])], ignore_index=True)
    else:
        df_medias = pd.DataFrame([nova_media])

    # Salva o arquivo atualizado
    df_medias.to_csv(medias_path, index=False)
 


if __name__ == "__main__":
    model_type = 'efficientnet_b2'
    n_fold=8
    split='kmeans'
    test_csv = f'splits/k{n_fold}/{split}/test.csv' 
    
    label_mappings ={
            'ADI': 0,
            'DEB': 1,
            'LYM': 2,
            'MUC': 3,
            'MUS': 4,
            'NOR': 5,
            'STR': 6,
            'TUM': 7,
        }
    num_exp=[243]
    exp = f"experimento_{num_exp[0]}"

    eval(model_type, test_csv, num_classes=8,batch_size=64, experimento=exp, n_folds=8,dp=0.5,label_mapping=label_mappings)
    