import torch
import pandas as pd
from transformers import PreTrainedTokenizer

class Tokenizer:
    """
    Classe per a la tokenització i codificació d'etiquetes (Style: PascalCase).
    """

    def __init__(self, df: pd.DataFrame, tokenizer: PreTrainedTokenizer):
        """
        Inicialitza la classe amb les dades i el tokenitzador.
        Nota: __init__ és un mètode màgic de Python i sempre s'escriu així.
        """
        self.df = df
        self.tokenizer = tokenizer
    
    def GetTokenizedSentences(self):
        """
        Tokenitza les frases de la columna 'sentence'.
        """
        return self.tokenizer(
            self.df['sentence'].tolist(), 
            truncation=True, 
            padding="max_length", 
            max_length=512,
            return_tensors="pt"
        )

    def GetMultiHotLabels(self, numLabels: int, labelToId: dict, idToLabel: dict):
        """
        Genera vectors One-Hot (o Multi-Hot) per a classificació.
        """
        vectorsLabels = []
        
        for listaEtiquetes in self.df['labels']:
            # 1. Vector de zeros
            vectorTarget = torch.zeros(numLabels, dtype=torch.float32)
            
            # 2. Assignació d'etiquetes
            for etiqueta in listaEtiquetes:
                if etiqueta in labelToId:
                    idx = labelToId[etiqueta]
                    vectorTarget[idx] = 1.0
            
            vectorsLabels.append(vectorTarget)
            
        self.df['vectorLabels'] = vectorsLabels
        return self