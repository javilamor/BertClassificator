import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import multilabel_confusion_matrix, classification_report
from tqdm import tqdm
import infrastructure.constants as ct

class LocalModel:
    """
    Classe per carregar, inferir i avaluar models de Transformers (BERT/RoBERTa)
    ajustats per a classificació Multi-Label.
    """

    def __init__(self, path: str):
        """
        Inicialitza la instància amb la ruta del model.
        Detecta automàticament si hi ha GPU disponible.
        """
        self.path = path
        self.model = None
        self.tokenizer = None
        self.id2label = {}
        self.testDataset = None
        
        # Configuració del dispositiu (GPU vs CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f" Dispositiu seleccionat: {self.device}")

    def LoadModel(self, alternativePath: str = None):
        """
        Carrega el model i el tokenitzador des del disc.
        Mou el model a la GPU si és possible.
        """
        if alternativePath is not None:
            self.path = alternativePath

        print(f" Carregant model i tokenitzador des de: {self.path}...")

        try:
            # Carregar arquitectura i pesos
            self.model = AutoModelForSequenceClassification.from_pretrained(self.path)
            self.tokenizer = AutoTokenizer.from_pretrained(self.path)
        except Exception as e:
            print(f" Error carregant el model a '{self.path}'.")
            print(f"Detalls: {e}")
            exit()
        
        # Moure el model a la memòria de la GPU/CPU
        self.model.to(self.device)
        self.model.eval() # model en mode avaluació
        print(" Model carregat correctament.")

    def LoadLabels(self, idsToLabel: dict):
        """
        Carrega manualment el mapa d'etiquetes i verifica la consistència amb el model.
        """
        num_labels_model = self.model.config.num_labels
        num_labels_mapa = len(idsToLabel)

        if num_labels_model != num_labels_mapa:
            print(f" ERROR CRÍTIC: El model espera {num_labels_model} sortides,")
            print(f" però el mapa proporcionat en té {num_labels_mapa}.")
            exit()

        self.id2label = idsToLabel
        print(f" Mapa d'etiquetes manual carregat ({num_labels_mapa} classes).")

    def LoadPredictionMode(self, idsToLabel: dict = None):
        """
        Prepara el model per fer prediccions, intentant llegir la configuració interna.
        Si falla, utilitza el mapa manual.
        """
        # Recuperar les etiquetes del config.json del model
        if hasattr(self.model.config, 'id2label') and self.model.config.id2label:
            self.id2label = self.model.config.id2label
        else:
            print(" Avís: 'id2label' no trobat a la configuració automàtica.")
            
        if idsToLabel is not None and not self.id2label:
            print(" -> Usant 'id2label' manual proporcionat.")
            self.id2label = idsToLabel

    def PredictSentence(self, sentence: str = None):
        """
        Mètode públic per fer inferència sobre una frase o executar un banc de proves.
        """
        print("\n--- INFERÈNCIA ---")
        
        if sentence is not None:
            prediccio = self._PredictLabelsInternal(sentence, threshold=0.5)
            print(f" Text: '{sentence}'\n Predicció: {prediccio}")    
        else:
            self._RunSanityCheck()

    def SetTestDataset(self, dataset):
        """
        Assigna el Dataset de Hugging Face per a l'avaluació massiva.
        """
        self.testDataset = dataset

    def GenerateMultiLabelAnalysis(self, threshold: float = 0.5):
        """
        Executa el model sobre tot el TestDataset, calcula mètriques (F1, Precision, Recall)
        i genera matrius de confusió visuals.
        """
        if self.testDataset is None:
            print(" Error: No s'ha carregat cap TestDataset. Usa SetTestDataset() primer.")
            return

        print(f"\n Analitzant Rendiment Multi-Label ({len(self.testDataset)} mostres)...")
        
        all_preds = []
        all_labels = []

        # Optimització: Creem el mapa invers una sola vegada fora del bucle
        label2id = {v: k for k, v in self.id2label.items()}
        num_classes = len(self.id2label)

        self.model.eval()

        # Iterem amb barra de progrés
        for item in tqdm(self.testDataset, desc="Calculant prediccions"):
            
            # --- 1. Tokenització i GPU ---
            inputs = self.tokenizer(
                item['sentence'], 
                return_tensors="pt", 
                truncation=True, 
                padding="max_length", # Consistent amb l'entrenament
                max_length=512
            ).to(self.device)

            # --- 2. Forward Pass ---
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits

            # --- 3. Sigmoid + Llindar ---
            # Passem a CPU i Numpy per processar
            probs = torch.sigmoid(logits).cpu().numpy()[0]
            pred_vector = (probs > threshold).astype(int)
            all_preds.append(pred_vector)

            # --- 4. Processar Ground Truth (Etiquetes Reals) ---
            raw_labels = item['label']
            true_vector = np.zeros(num_classes, dtype=int)

            # Convertir noms d'etiquetes a índexs One-Hot
            for label_name in raw_labels:
                if label_name in label2id:
                    idx = label2id[label_name]
                    true_vector[idx] = 1
            
            all_labels.append(true_vector)

        # Convertir llistes a arrays numpy per scikit-learn
        y_true = np.array(all_labels)
        y_pred = np.array(all_preds)

        # --- 5. Generar Informes ---
        noms_labels = [self.id2label[i] for i in range(len(self.id2label))] if self.id2label else None
        
        print("\n--- CLASSIFICATION REPORT ---")
        # zero_division=0 evita warnings quan una classe no apareix mai
        print(classification_report(y_true, y_pred, target_names=noms_labels, zero_division=0))

        # --- 6. Visualització ---
        print("\n Generant matrius de confusió...")
        mcm = multilabel_confusion_matrix(y_true, y_pred)
        self._PlotMultilabelMatrices(mcm, noms_labels)


    def _PredictLabelsInternal(self, text: str, threshold: float = 0.5):
        """
        Lògica interna d'inferència: Tokenització -> Model -> Sigmoid -> Filtre.
        """
        if not self.id2label:
            return ["Error: No labels loaded"]

        # Tokenització
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True,
            padding=True,
            max_length=512
        ).to(self.device)

        # Model
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Probabilitats
        probs = torch.sigmoid(outputs.logits)[0]
        
        labels_resultat = []
        for i, prob in enumerate(probs):
            if prob.item() > threshold:
                if i in self.id2label:
                    labels_resultat.append(self.id2label[i])
        
        return labels_resultat

    def _RunSanityCheck(self):
        """
        Executa un conjunt de frases de prova predefinides.
        """
        examples = [
            "Un hombre ha robado un coche y ha huído por la Diagonal.",
            "Llamada por colisión de dos coches después de ruídos en el parque",
            "Hoy hace sol e iré a la playa."
        ]
        for ex in examples:
            print(f"Input: {ex} \n -> {self._PredictLabelsInternal(ex)}\n")

    def _PlotMultilabelMatrices(self, mcm, noms_labels):
        """
        Genera i guarda una imatge amb les matrius de confusió per a cada classe.
        """
        num_labels = len(mcm)
        cols = 3
        rows = (num_labels // cols) + 1 if (num_labels % cols) != 0 else (num_labels // cols)
        
        # Ajust dinàmic de la mida de la imatge
        plt.figure(figsize=(15, 4 * rows))
        
        for i in range(num_labels):
            cm = mcm[i]
            nom = noms_labels[i] if noms_labels else f"Class {i}"
            
            ax = plt.subplot(rows, cols, i + 1)
            
            # Heatmap de Seaborn
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                        xticklabels=['No', 'Sí'], yticklabels=['No', 'Sí'])
            
            ax.set_title(f"Clase: {nom}")
            ax.set_ylabel('Real')
            ax.set_xlabel('Predit')

        plt.tight_layout()
        
        # Creació de directori si no existeix
        os.makedirs(os.path.dirname(ct.imagesConfusionMatrix), exist_ok=True)
        
        time_str = datetime.datetime.now().strftime('%d-%m-%Y_%H-%M-%S')
        rutaImage = f"{ct.imagesConfusionMatrix}_confusion_matrix_{time_str}.png"
        
        plt.savefig(rutaImage, dpi=300)
        plt.close()
        print(f" Imatge guardada a: {rutaImage}")