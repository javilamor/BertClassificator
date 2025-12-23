import torch
import torch.nn.functional as F
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import Dataset, DatasetDict
from infrastructure.enums import Languages
from manage_sentences import Manage
import infrastructure.constants as ct

class Bert:
    """
    Classe encarregada de gestionar el model Transformer (BERT/RoBERTa):
    Càrrega, Tokenització, Creació de Labels Multi-Hot i preparació del Dataset.
    """

    def __init__(self, language: Languages, maxLabels: int, labelToId: dict):
        """
        Inicialitza la configuració del model segons l'idioma.

        Args:
            language (Languages): Enum amb l'idioma seleccionat.
            maxLabels (int): Nombre total d'etiquetes possibles (dimensió de sortida).
            labelToId (dict): Diccionari de mapeig {Nom -> ID}.
        """
        if not isinstance(language, Languages):
            raise TypeError(f"L'idioma ha de ser de tipus 'Languages', no {type(language)}")
        
        self.language = language
        self.maxLabels = maxLabels
        self.labelToId = labelToId
        self.tokenizer = None
        self.model = None
        self.dataset = None
        self.datasetFinal = None

        # Selecció del model base segons l'idioma
        models_map = {
            Languages.CATALA.name: "projecte-aina/roberta-base-ca-v2",
            Languages.CASTELLA.name: "bertin-project/bertin-roberta-base-spanish"
        }
        
        # Si no troba l'idioma, per defecte usa el català
        self.modelName = models_map.get(self.language.name, "projecte-aina/roberta-base-ca-v2")

    def LoadModel(self):
        """
        Descarrega i carrega en memòria el Tokenitzador i el Model de Hugging Face.
        Configura el model per a 'multi_label_classification'.
        """
        print(f" Carregant Tokenizer i Model: {self.modelName}...")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.modelName)
            print(f"Classe del Tokenitzador: {type(self.tokenizer).__name__}")

            if self.tokenizer.is_fast:
                # Accedim al motor de Rust (biblioteca 'tokenizers')
                model_type = type(self.tokenizer.backend_tokenizer.model).__name__
                print(f"Tipus de Model intern: {model_type}")

            print(f"Fitxers de vocabulari: {self.tokenizer.vocab_files_names}")

            print(" Tokenitzador carregat correctament.")
        except Exception as e:
            print(f" Error crític carregant el tokenitzador: {e}")
            exit()

        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.modelName, 
                num_labels=self.maxLabels,
                problem_type="multi_label_classification", 
                id2label={v: k for k, v in self.labelToId.items()}, 
                label2id=self.labelToId
            )
            print(" Model carregat correctament.")
            
        except Exception as e:
            print(f"\n ERROR EN LA CÀRREGA DEL MODEL ")
            print("Possibles causes: Sense internet, Firewall corporatiu o nom del model incorrecte.")
            print(f"Detall: {e}")
            exit()

    def TokenizeSentences(self, batch):
        """
        Funció de mapatge per tokenitzar un lot (batch) de frases.
        """
        return self.tokenizer(
            batch['sentence'], 
            truncation=True, 
            padding="max_length", # Omple fins a 512 amb [PAD]
            max_length=512
        )

    def CreateMultiHotLabels(self, batch):
        """
        Converteix la llista d'etiquetes en un vector Multi-Hot (float).
        Ex: ['A', 'C'] en un univers [A, B, C] -> [1.0, 0.0, 1.0]
        """
        vectors_labels = []
        
        for llista_etiquetes in batch['label']:
            # 1. Crear un vector de zeros (Important: float32 per a BCEWithLogitsLoss)
            vector_target = torch.zeros(self.maxLabels, dtype=torch.float32)
            
            # 2. Marcar amb un 1.0 les posicions actives
            for etiqueta in llista_etiquetes:
                if etiqueta in self.labelToId: 
                    idx = self.labelToId[etiqueta]
                    vector_target[idx] = 1.0
            
            vectors_labels.append(vector_target)
            
        # Retornar un diccionari, funció .map()
        return {'labels': vectors_labels}

    def ApplyTransformationToDataFrame(self, management: Manage):
        """
        Orquestra tot el procés: Pandas -> Dataset -> Tokenització -> Vectorització -> Neteja.
        """
        print("\n--- Iniciant Transformació de Dades ---")
        
        dfTrain = management.GetTrain()
        dfTest = management.GetTest()

        # Convertir Pandas a Hugging Face Dataset
        self.dataset = DatasetDict({
            'train': Dataset.from_pandas(dfTrain),
            'test': Dataset.from_pandas(dfTest)
        })
        
        # 1. Tokenitzar
        print(" -> Tokenitzant frases...")
        datasetTokenized = self.dataset.map(self.TokenizeSentences, batched=True)
        
        # 2. Crear Vectors Multi-Hot
        print(" -> Generant vectors Multi-Hot...")
        self.datasetProcessed = datasetTokenized.map(self.CreateMultiHotLabels, batched=True)
      
        # 3. Netejar de columnes originals, not used yet
        cols_to_remove = ['sentence', 'label', 'label_str'] # Afegit label_str per seguretat
        # Filtrar només les que existeixen ¿error?
        cols_existents = [c for c in cols_to_remove if c in self.datasetProcessed['train'].column_names]
        self.datasetFinal = self.datasetProcessed
        self.SaveDatasetToDisk()
        
        datasetFinal = self.datasetProcessed.remove_columns(cols_existents)
        
        # 4. Format PyTorch
        datasetFinal.set_format("torch")

        print("\n DATASET FINAL LLEST.")
        print(f"Mida Train: {len(datasetFinal['train'])}")
        print(f"Mida Test: {len(datasetFinal['test'])}")
        
        # Verificació visual
        print("\n--- Exemple del primer element ---")
        ex = datasetFinal['train'][0]
        print(f"Input IDs Shape: {ex['input_ids'].shape}")
        print(f"Labels Shape: {ex['labels'].shape}")
        print(f"Labels Vector: {ex['labels']}") # [0., 1., 0., ...]

        self.datasetFinal = datasetFinal

    def SaveDatasetToDisk(self):
        """
        Guarda el dataset processat a disc per a ús futur.
        """
        if self.datasetFinal is not None:
            print(f" Guardant dataset a {ct.DatasetPath}...")
            self.datasetFinal.save_to_disk(ct.DatasetPath)
        else:
            print(" No hi ha cap dataset processat per guardar.")

    