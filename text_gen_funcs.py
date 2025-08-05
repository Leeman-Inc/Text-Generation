import nltk, re, numpy as np, torch.nn as nn, torch, random, matplotlib.pyplot as plt, seaborn as sns, pandas as pd
from sklearn.metrics import accuracy_score 
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

SEQ_LEN = 40
STEP_SIZE = 3

class charDataset(Dataset):
    def __init__(self, sents, next):
        self.sents = sents
        self.next = next

    def __len__(self):
        return len(self.sents)
    
    def __getitem__(self, idx):
        x = self.sents[idx]
        y = self.next[idx]
        return torch.tensor(x, dtype = torch.long), torch.tensor(y, dtype = torch.long)

def clean(text):
    for i in range(len(text) -1, -1, -1):
        if text[i] in '\'-':
            text[i-1] = text[i-1] + text[i] + text[i+1]
            del text[i+1]
            del text[i]
            i = i - 1
        elif text[i] in '.!?':
            text[i-1] = text[i-1] + text[i]
            del text[i]
            i = i - 1
        elif text[i].isspace():
            del text[i]
        return text
        
def train_epoch(model, iterator, optimizer, criterion):

   epoch_loss = 0
   epoch_acc = 0
   model.train()

   for batch_texts, batch_labels in iterator:
      batch_texts = batch_texts.to(DEVICE)
      batch_labels = batch_labels.to(DEVICE)

      optimizer.zero_grad()
      predictions = model(batch_texts).squeeze(1)
      loss = criterion(predictions, batch_labels)

      preds_np = predictions.detach().cpu().numpy()
      preds_class = preds_np.argmax(axis=1)  # predicted class indices

      labels_np = batch_labels.detach().cpu().numpy()

      acc = accuracy_score(labels_np, preds_class)
      
      loss.backward()
      optimizer.step()

      epoch_loss += loss.item()
      epoch_acc += acc

   return epoch_loss / len(iterator), epoch_acc / len(iterator)

def evaluate_epoch(model, iterator, criterion):
   epoch_loss = 0
   epoch_acc = 0
   model.eval()

   with torch.no_grad():
      for batch_texts, batch_labels in iterator:
         batch_texts = batch_texts.to(DEVICE)
         batch_labels = batch_labels.to(DEVICE)

         predictions = model(batch_texts).squeeze(1)
         loss = criterion(predictions, batch_labels)

         preds_np = predictions.detach().cpu().numpy()
         preds_class = preds_np.argmax(axis=1)  # predicted class indices

         labels_np = batch_labels.detach().cpu().numpy()
         acc = accuracy_score(labels_np, preds_class)

         epoch_loss += loss.item()
         epoch_acc += acc

   return epoch_loss / len(iterator), epoch_acc / len(iterator)

def sample(prediction, temperature = 1.0):
    preds = np.asarray(prediction).astype('float64')
    preds = np.log(preds) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


