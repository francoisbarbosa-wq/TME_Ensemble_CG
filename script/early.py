class EarlyStop:
    def __init__(self, patience=3, delta=0.01):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.loss_window = []

    def check(self, loss):
       # self.loss_window.append(loss)
        
        # Mantém apenas os últimos 'window' valores
        #if len(self.loss_window) > 2:
         #   self.loss_window.pop(0)

        if self.best_loss is None:
            self.best_loss = loss
        #elif loss > self.loss_window[0] - self.delta :
        elif loss > self.best_loss - self.delta :
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = loss
            self.counter = 0
        print(f"[ES] Val loss: {loss:.4f}, Best: {self.best_loss:.4f}, Counter: {self.counter}")
        return self.early_stop
    def get_counter(self):
      return self.counter
