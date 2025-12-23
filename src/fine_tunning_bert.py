import torch
import numpy as np
import infrastructure.constants as ct
from transformers import Trainer, TrainingArguments
from sklearn.metrics import f1_score, recall_score, precision_score
from datasets import DatasetDict

class Train:
    """
    Classe encarregada de la configuració i execució de l'entrenament (Fine-Tuning).
    """

    def __init__(self, dataset: DatasetDict, bertBase, tokenizer):
        """
        Inicialitza la classe d'entrenament.

        Args:
            dataset (DatasetDict): Dataset de Hugging Face amb particions 'train' i 'test'.
            bertBase: El model carregat (AutoModelForSequenceClassification).
            tokenizer: El tokenitzador associat al model.
        """
        self.dataset = dataset
        self.bert = bertBase
        self.tokenizer = tokenizer
        self.testDatasetFinal = None

    def ComputeMetrics(self, evalPred):
        """
        Calcula mètriques d'avaluació personalitzades per a Multi-Label.
        S'executa al final de cada 'epoch'.
        """
        logits, labels = evalPred
        
        # 1. Aplicar Sigmoid - Multi-label
        # Convertir logits a probabilitats (0 a 1)
        sigmoid = 1 / (1 + np.exp(-logits))
        
        # 2. Prediccions es basen en un llindar
        llindar = 0.5
        predictions = (sigmoid > llindar).astype(int)
        
        # 3. Calcular mètriques
        # average='micro': desequilibri de classes?? en teoria no, però...
        # zero_division=0: Per si no hi ha etiquetes
        f1 = f1_score(labels, predictions, average='micro', zero_division=0)
        recall = recall_score(labels, predictions, average='micro', zero_division=0)
        precision = precision_score(labels, predictions, average='micro', zero_division=0)
        
        return {
            'f1_micro': f1,
            'recall_micro': recall,
            'precision_micro': precision
        }

    def RunTraining(self, trainedModelPath: str):
        """
        Configura els hiperparàmetres i llança el bucle d'entrenament.
        """
        
        # --- 1. DIVISIÓ DE DADES ---
        # El dataset 'train' -> Train (90%) i Validation (10%)
        # El dataset 'test' -> matriu de confusió final.
        print(" Dividint el dataset d'entrenament en Train i Validation (90/10)...")
        splits = self.dataset['train'].train_test_split(test_size=0.1, seed=42)

        train_dataset = splits['train']
        eval_dataset = splits['test']
        
        # Guardar el test final per a més tard
        self.testDatasetFinal = self.dataset['test']

        print(f" -> Dades Train: {len(train_dataset)}")
        print(f" -> Dades Validació: {len(eval_dataset)}")
        print(f" -> Dades Test Final: {len(self.testDatasetFinal)}")

        # --- 2. CONFIGURACIÓ (ARGUMENTS) ---
        print(" Configurant TrainingArguments...")
        
        # Comprovar maquinari per a precisió mixta (BF16 vs FP16)
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        use_fp16 = torch.cuda.is_available() and not use_bf16
        
        if use_bf16: print(" -> Mode BF16 activat (Rendiment màxim).")
        elif use_fp16: print(" -> Mode FP16 activat (Alta compatibilitat).")
        else: print(" -> Mode CPU/FP32 (Lent).")

        training_args = TrainingArguments(
            output_dir=ct.outputModelPath,
            
            # --- Hiperparàmetres ---
            num_train_epochs=15,             # Nombre de passades completes
            learning_rate=2e-5,              # Velocitat d'aprenentatge (baixa per a fine-tuning)
            per_device_train_batch_size=16,  # Mida del lot (baixar a 8 si tens errors OOM)
            per_device_eval_batch_size=16,
            
            # --- Optimització Maquinari ---
            bf16=use_bf16,                   # Ampere+ GPUs (A100, 3090, 4090)
            fp16=use_fp16,                   # Older GPUs (T4, V100, 2080, 1080)
            dataloader_num_workers=4,        # Paral·lelisme en càrrega de dades
            
            # --- Estratègia de Guardat ---
            eval_strategy="epoch",     # Avaluar cada epoch
            save_strategy="epoch",           # Guardar checkpoint cada epoch
            save_total_limit=1,              # Guardar NOMÉS l'últim/millor checkpoint per estalviar espai
            load_best_model_at_end=True,     # Al final, carregar el millor, no l'últim
            metric_for_best_model="f1_micro", # Mètrica per decidir quin és el "millor"
            greater_is_better=True,
            
            # --- Logging ---
            logging_steps=100,
            warmup_steps=500,                # Escalfament del learning rate
            weight_decay=0.01,               # Regularització per evitar overfitting
        )

        # --- 3. CREACIÓ DEL TRAINER ---
        print(" Inicialitzant el Trainer de Hugging Face...")
        trainer = Trainer(
            model=self.bert,
            args=training_args,
            train_dataset=train_dataset,    
            eval_dataset=eval_dataset,       
            tokenizer=self.tokenizer,            
            compute_metrics=self.ComputeMetrics,       
        )

        # --- 4. EXECUCIÓ ---
        print("\n--- INICIANT ENTRENAMENT  ---")
        trainer.train()
        print("\n--- ENTRENAMENT FINALITZAT ---")

        # --- 5. DESAR RESULTATS ---
        print(f" Desant el millor model a '{trainedModelPath}'...")
        trainer.save_model(trainedModelPath)
        trainer.save_model(ct.apiModelPath)
        self.tokenizer.save_pretrained(trainedModelPath)
        self.tokenizer.save_pretrained(ct.apiModelPath)
        
        print("\n Procés completat amb èxit.")

    def SaveTestDatasetToDisk(self):
        """
        Guarda el subconjunt de test a disc per a l'avaluació final (matrius de confusió).
        """
        if self.testDatasetFinal is None:
            print(" No hi ha cap dataset de test per guardar. Has executat RunTraining primer?")
            return

        print(f" Guardant dataset de test a '{ct.DatasetPath}'...")
        self.testDatasetFinal.save_to_disk(ct.testDatasetPath)