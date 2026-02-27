# main
import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import time
import utils
from torch.utils.data import DataLoader
from data import CustomDataset
from tensor import Log
from early import EarlyStop
from torch.optim.lr_scheduler import ReduceLROnPlateau
from eval import eval,eval_fold
from focal import FocalLoss

import numpy as np

 

######################
# Parameter settings #
######################

model_types = ['efficientnet_base']   # ['efficientnet', 'vit','efficientnetShallow','vgg16','vgg19', 'googlenet', 'resnet18', 'resnet34', 'resnet50', 'resnet101', 'mobilenetv2', 'alexnet' ] 

h_parm = { 'dropout':0.5,
           'optimizer':['Adam', 0.001,  1e-4],
           'eary':[10, 0.00], 
           'reduce':[0.5, 2, 3],
           'batch_size':64,
           'bottleneck':None
            }

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
splits_dir = 'splits'
n_folds = 8
num_classes = 8
b_size=h_parm['batch_size']
EPOCHS=50
splits=[ 'kmeans/'] # Split desejado

# 
label_mappings = [{
            'ADI': 0,
            'DEB': 1,
            'LYM': 2,
            'MUC': 3,
            'MUS': 4,
            'NOR': 5,
            'STR': 6,
            'TUM': 7,
        }]
 

####################################
# #       Data Conversion          #
#################################### 

augmented=False # True para aumento de dados

transform = utils.get_transforms()

if augmented:
    train_transform = utils.get_train_transforms()
else:
    train_transform=transform

####################################
# # Cross-validate each model type #
####################################

for split, label_mapping in zip( splits,label_mappings):
    for model_type in model_types:
        experimento = utils.make_dir()
        print(f"Starting training for model type: {model_type}")
        log = Log(b_size, f'{model_type}_{experimento}' )
        results = []
        results_epoch =[]

        for fold in range(1, n_folds + 1):
            start_time_fold = time.time()
            print(f"Starting Fold {fold} for {model_type}")
            
            train_df = pd.read_csv(f'{splits_dir}/k{n_folds}/{split}train_fold_{fold}.csv')
            val_df = pd.read_csv(f'{splits_dir}/k{n_folds}/{split}val_fold_{fold}.csv')

            train_dataset = CustomDataset(train_df, transform=train_transform,label_mapping=label_mapping )
            val_dataset = CustomDataset(val_df, transform=transform,label_mapping=label_mapping)

            train_loader = DataLoader(train_dataset, batch_size=b_size,shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=b_size, shuffle=False)

            model = utils.select_model(model_type, num_classes=num_classes, dropout=h_parm['dropout'], bottleneck_dim=h_parm['bottleneck']).to(device)
            
            ########################################################
            # Criar dataframe com as informações e Salva em CSV ####
            ########################################################

            parametro, parm_train = utils.count_parameters(model)
            param_df = pd.DataFrame([{
                'Modelo': model_type,
                'Fold': fold,
                'Total de Parâmetros': parametro,
                'Parâmetros Treináveis': parm_train
            }])
            param_df.to_csv(f'results/{experimento}/models/{model_type}_fold_{fold}_params.csv', index=False)

            #####################################################3

            optimizer = optim.Adam(model.parameters(), lr=h_parm['optimizer'][1], weight_decay=h_parm['optimizer'][2])
            criterion = nn.CrossEntropyLoss()
            early_stop = EarlyStop(patience=h_parm['eary'][0], delta=h_parm['eary'][1])
            scheduler = ReduceLROnPlateau(optimizer, mode='min',
                                    factor=h_parm['reduce'][0],
                                    patience=h_parm['reduce'][1],
                                    cooldown=h_parm['reduce'][2])  


            best_val_loss = float('inf')
            results_best_epoch=[]
            best_model_state = None

            ####################################
            # #           Treinamento       # #
            ####################################
            for epoch in range(1,EPOCHS): 
                
                train_loss, train_preds, train_labels = utils.train_epoch(model, train_loader, criterion, optimizer, device)
                val_loss, val_preds, val_labels = utils.validate_epoch(model, val_loader, criterion, device)
                train_accuracy, train_auc, train_f1, train_recall, train_precision = utils.calculate_metrics(train_preds, train_labels,num_classes)
                val_accuracy, val_auc, val_f1, val_recall, val_precision = utils.calculate_metrics(val_preds, val_labels,num_classes)

                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = model.state_dict()
                    results_best_epoch=[epoch,train_loss,train_accuracy, train_auc, train_f1, train_recall, train_precision, val_loss, val_accuracy, val_auc, val_f1, val_recall, val_precision]
                    val_df = pd.DataFrame({'val_label': val_labels, 'val_preds': val_preds})
                    val_df.to_csv(f'results/{experimento}/result_predict/{model_type}_val_fold_{fold}.csv', index=None)
            
                ####################################
                # #      Log TensorBoard          #
                ####################################
                log.log_metrics(train_loss, epoch, scalar_name=f'{model_type}-{fold}/loss/train')
                log.log_metrics(val_loss, epoch, scalar_name=f'{model_type}-{fold}/loss/val')

                log.log_metrics(train_accuracy, epoch, scalar_name=f'{model_type}-{fold}/ACC/train')
                log.log_metrics(val_accuracy, epoch, scalar_name=f'{model_type}-{fold}/ACC/val')

                log.log_metrics(train_auc, epoch, scalar_name=f'{model_type}-{fold}/AUC/train')
                log.log_metrics(val_auc, epoch, scalar_name=f'{model_type}-{fold}/AUC/val')

                log.log_metrics(train_f1, epoch, scalar_name=f'{model_type}-{fold}/f1/train')
                log.log_metrics(val_f1, epoch, scalar_name=f'{model_type}-{fold}/f1/val')

                log.log_metrics(train_recall, epoch, scalar_name=f'{model_type}-{fold}/recall/train')
                log.log_metrics(val_recall, epoch, scalar_name=f'{model_type}-{fold}/recall/val')

                log.log_metrics(train_precision, epoch, scalar_name=f'{model_type}-{fold}/precision/train')
                log.log_metrics(val_precision, epoch, scalar_name=f'{model_type}-{fold}/precision/val')


                results_ep=[epoch,train_loss,train_accuracy, train_auc, train_f1, train_recall, train_precision, val_loss, val_accuracy, val_auc, val_f1, val_recall, val_precision]
                scheduler.step(val_loss)
                if early_stop.check(val_loss):
                    print(f"Parada antecipada na época {epoch}")
                    break

                print(f"LR:{scheduler.get_last_lr()[-1]}, Fold {fold}, Epoch {epoch}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Train AUC: {train_auc:.4f}, Val AUC: {val_auc:.4f},Train ACC:{train_accuracy:.4f}, Val ACC:{val_accuracy:.4f}, Train F1 Score:{train_f1:.4f}, Val F1 Score:{val_f1:.4f}")
                results_epoch = utils.report_metric(results_epoch,results_ep,fold)    
            
            end_time_fold = time.time()
            execution_time_fold = (end_time_fold - start_time_fold) / 60

            # Salva o melhor Modelo
            utils.save_model(best_model_state, f'results/{experimento}/models/{model_type}_fold_{fold}.pth')
        

            # Calcula resultados por fold
            results = utils.report_metric(results,results_best_epoch,fold, execution_time_fold )
            
            pd.DataFrame(results).to_csv(f'results/{experimento}/{model_type}_cross_val_results_best_fold{fold}.csv', index=False) 
            pd.DataFrame(results_epoch).to_csv(f'results/{experimento}/{model_type}_cross_val_results_comp_fold{fold}.csv', index=False) 
            
            test_csv = f'splits/k{n_folds}/{split}test.csv' 
            eval_fold(model_type, test_csv, num_classes=num_classes,batch_size=b_size, experimento=experimento, fold=fold,dp=h_parm['dropout'],neo=h_parm['batch_size'],label_mapping=label_mapping)
  
    
        pd.DataFrame(results).to_csv(f'results/{experimento}/{model_type}_cross_val_best_results.csv', index=False)
        pd.DataFrame(results_epoch).to_csv(f'results/{experimento}/{model_type}_cross_val_comp_results.csv', index=False)

        test_csv = f'splits/k{n_folds}/{split}test.csv' 
        eval(model_type, test_csv, num_classes=num_classes,batch_size=b_size, experimento=experimento, n_folds=n_folds,dp=h_parm['dropout'],label_mapping=label_mapping)

        os.system("shutdown /s /t 1")  # desliga em 1 segundo
