from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score,confusion_matrix,accuracy_score
import numpy as np

class Metrics:
    def __init__(self, num_classes=8):
        self.num_classes = num_classes
        
        self.reset()
        self.accuracy =  []
        self.f1 =  []
        self.recall =  []
        self.conf_matrix =  []
 
    def reset(self):
        self.targets = []
        self.predictions = []
        self.losses = []

    def add_predictions(self, targets, predictions, loss=None):
        self.targets.extend(targets)
        self.predictions.extend(predictions)
        if loss is not None:
            self.losses.append(loss)

    def get_matrix(self):
      return confusion_matrix(self.targets, self.predictions)

    def calc_metrics(self):
        balanced_acc = balanced_accuracy_score(self.targets, self.predictions)
        f1 = f1_score(self.targets, self.predictions, average='binary', zero_division=0)
        recall = recall_score(self.targets, self.predictions, average='binary', zero_division=0)
        conf_matriz = confusion_matrix(self.targets, self.predictions)
        accuracy = accuracy_score(self.targets, self.predictions)
 
        # Adiciona os valores às respectivas listas
        self.balanced_acc.append(balanced_acc)
        self.f1.append(f1)
        self.recall.append(recall)
        self.accuracy.append(accuracy)
        self.conf_matrix.append(conf_matriz)

        return {
            'balanced_acc': balanced_acc,
            'f1_score': f1,
            'recall': recall,
            'accuracy':accuracy,


        }

    def get_matrix(self):
        return self.conf_matrix
    def result_metrics(self):
        # Calcula a média de todas as épocas para cada métrica
        result_balanced_acc = np.max(self.balanced_acc)
        result_f1 = np.max(self.f1)
        result_recall = np.max(self.recall)
        result_accuracy = np.max(self.accuracy)
        result_loss = np.min(self.avg_loss)



        return {
            'balanced_acc': result_balanced_acc,
            'f1_score': result_f1,
            'recall': result_recall,
            'loss': result_loss,
            'accuracy': result_accuracy,
             }

    def mean_metrics(self):
        # Calcula a média de todas as épocas para cada métrica
        result_balanced_acc = np.mean(self.balanced_acc)
        result_f1 = np.mean(self.f1)
        result_recall = np.mean(self.recall)
        result_accuracy = np.mean(self.accuracy)
        result_loss = np.mean(self.avg_loss)


        return {
            'balanced_acc': result_balanced_acc,
            'f1_score': result_f1,
            'recall': result_recall,
            'loss': result_loss,
            'accuracy': result_accuracy,
            }