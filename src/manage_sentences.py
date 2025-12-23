import pandas as pd
import json
import infrastructure.constants as ct
from sklearn.model_selection import train_test_split
from pathlib import Path
from datasets import Dataset, DatasetDict
import re # Importem re per les expressions regulars

class Manage:
    """
    Classe gestora del Dataset (ETL). S'encarrega de carregar, netejar, 
    pre-processar, dividir (Split) i guardar les dades per al model.
    """

    def __init__(self, df: pd.DataFrame = None):
        """
        Constructor de la classe.
        
        Args:
            df (pd.DataFrame, opcional): DataFrame inicial.
        """
        self.df = df
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.labels = []
        self.all_labels = set()

    def SetLabels(self):
        """
        Escaneja la columna 'label' per extreure totes les etiquetes úniques possibles.
        Ordena la llista alfabèticament per consistència.
        """
        self.all_labels = set()
        for llista_etiquetes in self.df['label']:
            self.all_labels.update(llista_etiquetes)
        
        self.labels = sorted(list(self.all_labels))

    def GetLabelToId(self) -> dict:
        """
        Retorna un diccionari de mapeig: { NomEtiqueta -> ID (int) }.
        """
        return {label: i for i, label in enumerate(self.labels)}

    def GetIdToLabel(self) -> dict:
        """
        Retorna un diccionari de mapeig invers: { ID (int) -> NomEtiqueta }.
        """
        return {i: label for i, label in enumerate(self.labels)}

    def SaveLabelsToJson(self):
        """
        Genera el mapa id2label i el guarda en un fitxer JSON a disc.
        Útil per carregar la configuració del model més endavant.
        """
        id2label = self.GetIdToLabel()
        print(f" Guardant {len(id2label)} etiquetes a '{ct.LabelsPath}'...")

        try:
            with open(ct.LabelsPath, 'w', encoding='utf-8') as f:
                json.dump(
                    id2label, 
                    f, 
                    indent=4,           # Format llegible
                    ensure_ascii=False  # Manté accents i caràcters especials
                )
            print(" Fitxer 'labels.json' generat correctament.")
        except Exception as e:
            print(f" Error guardant el fitxer JSON: {e}")
    
    def GetCountLabels(self) -> int:
        """
        Retorna el nombre total de classes/etiquetes úniques.
        """
        return len(self.labels)
    
    def CleanDF(self):
        """
        Elimina columnes auxiliars que ja no són necessàries, com 'label_str'.
        """
        if 'label_str' in self.df.columns:
            self.df = self.df.drop(columns=['label_str'])
            
    def FormatLabels(self):
        """
        Converteix la columna 'label_str' (text amb separadors '|') 
        en una llista de Python a la columna 'label'.
        """
        if self.df is None:
            raise Exception("No hi ha cap DataFrame carregat.")
        
        print("\n---- Formatant etiquetes... ----")
        
        # Converteix "EtiquetaA | EtiquetaB" -> ["EtiquetaA", "EtiquetaB"]
        self.df['label'] = self.df['label_str'].apply(
            lambda x: [label.strip() for label in x.split('|')] if isinstance(x, str) else []
        )
        print(self.df.head())
        
    def GetDF(self) -> pd.DataFrame:
        """
        Retorna el DataFrame actual.
        """
        return self.df
    
    def GetTrain(self) -> pd.DataFrame:
        """
        Retorna el conjunt d'entrenament (X + y concatenats).
        """
        return pd.concat([self.X_train, self.y_train], axis=1)
    
    def GetTest(self) -> pd.DataFrame:
        """
        Retorna el conjunt de test. Si no existeix en memòria, intenta carregar-lo de disc.
        """
        if self.X_test is None:
            return self.GetDatasetTestFromDisk()
        return pd.concat([self.X_test, self.y_test], axis=1)
    
    def SetDF(self, df: pd.DataFrame):
        """
        Sobreescriu el DataFrame intern.
        """
        self.df = df

    def SaveDatasetTest(self):
        """
        Guarda el conjunt de test a un fitxer CSV.
        """
        dfTest = self.GetTest()
        dfTest.to_csv(ct.testDatasetPath)

    def GetDatasetTestFromDisk(self):
        """
        Carrega el Dataset de test des del disc fent servir la llibreria `datasets`.
        """
        path = Path(ct.DatasetPath)
        if not path.exists():
            raise Exception("El Dataset no existeix al disc.")
        
        dataset = DatasetDict.load_from_disk(ct.DatasetPath)
        if dataset is None or 'test' not in dataset:
            raise Exception("El Dataset carregat no conté la partició 'test'.")
        
        return dataset['test']
    
    def GetDataFrameFromDictionary(self, dict_test: Dataset) -> pd.DataFrame:
        """
        Converteix un objecte Dataset (Hugging Face) a Pandas DataFrame.
        """
        if dict_test is None:
            raise ValueError("L'argument dict_test és null.")
        
        return dict_test.to_pandas()

    def SplitData(self):
        """
        Realitza una divisió Train/Test estratificada MANUAL per a multi-label.
        Assegura que ALMENYS un exemple de cada etiqueta estigui present al Train.
        """
        if not hasattr(self, 'labels') or not self.labels:
            self.SetLabels()

        print("Iniciant Split estratificat manual per Multi-Label...")

        # 1. IDENTIFICAR "LLAVORS" (garantir totes les etiquetes)
        train_indices = set()
        sorted_labels = sorted(list(self.labels)) 

        for label in sorted_labels:
            # Buscar files que continguin aquesta etiqueta
            matches = self.df[self.df['label'].apply(lambda x: label in x)].index
            if len(matches) > 0:
                # Agafar la primera coincidència per assegurar que l'etiqueta entra al train
                train_indices.add(matches[0])
        
        print(f" -> Assegurades {len(train_indices)} files al Train (cobertura mínima).")

        # 2. SEPARAR LA RESTA DE DADES
        all_indices = set(self.df.index)
        remaining_indices = sorted(list(all_indices - train_indices))
        
        # 3. SPLIT ALEATORI DE LA RESTA (80/20 estàndard)
        if remaining_indices:
            idx_train_rest, idx_test = train_test_split(
                remaining_indices, 
                test_size=0.2, 
                random_state=42
            )
        else:
            idx_train_rest, idx_test = [], []
        
        # 4. UNIR-HO TOT
        final_train_indices = sorted(list(train_indices) + idx_train_rest)
        final_test_indices = sorted(idx_test)

        # 5. CREAR ELS CONJUNTS FINALS
        df_train = self.df.loc[final_train_indices]
        df_test = self.df.loc[final_test_indices]

        print(f" -> Mida Train Final: {len(df_train)}")
        print(f" -> Mida Test Final: {len(df_test)}")

        # Separem X i y
        self.X_train = df_train.drop(['label', 'label_str'], axis=1, errors='ignore') 
        self.y_train = df_train['label']
        self.X_test = df_test.drop(['label', 'label_str'], axis=1, errors='ignore')
        self.y_test = df_test['label']
        
        # Verificació de seguretat
        self.__CheckLabelsInTrain()

    def __CheckLabelsInTrain(self):
        """
        Mètode privat per verificar que no hem perdut cap etiqueta durant el split.
        """
        etiquetes_train = set()
        for llista in self.y_train:
            etiquetes_train.update(llista)
            
        missing = set(self.labels) - etiquetes_train
        
        if len(missing) == 0:
            print(" ÈXIT: Totes les etiquetes estan presents al conjunt d'entrenament.")
        else:
            print(f" ALERTA: Falten aquestes etiquetes al train: {missing}")

    def PreprocessSentences(self):
        """
        Executa la pipeline de neteja de text sobre la columna 'sentence'.
        (Abans preprocessSentences)
        """
        self.__MinusSentence()
        self.__OnlyStrSentence()
        self.__CleanWebCharacters()

    # --- Mètodes Privats de Neteja ---
    
    def __MinusSentence(self):
        self.df['sentence'] = self.df['sentence'].str.lower()

    def __OnlyStrSentence(self):
        self.df['sentence'] = self.df['sentence'].apply(lambda x: x if isinstance(x, str) else "")
       
    def __CleanWebCharacters(self):
        # Expressions regulars compilades (més eficient si es crida molt)
        noURL = r'https?://\S+'
        noHttp = r'<.*?>'
        noManyBackSpace = r'\s+'
        
        self.df['sentence'] = self.df['sentence'].str.replace(noURL, '', regex=True)
        self.df['sentence'] = self.df['sentence'].str.replace(noHttp, '', regex=True)
        self.df['sentence'] = self.df['sentence'].str.replace(noManyBackSpace, ' ', regex=True)

    def ShowProportionClassification(self):
        """
        Mostra per pantalla les estadístiques i proporcions de les etiquetes.
        """
        print(self.df.head())
        labels_explotades = self.df['label'].explode()
        
        print("--- Recompte d'etiquetes ---")
        print(labels_explotades.value_counts())

        print("\n--- Distribució (Percentatge) ---")
        print(labels_explotades.value_counts(normalize=True) * 100)
        
    def SaveClassification(self):
        """
        Guarda el recompte d'etiquetes en un fitxer de text.
        """
        labels_explotades = self.df['label'].explode()
        labels_explotades.value_counts().to_csv(
            "classficicacions_individuals.txt",
            sep='\t',
            encoding='utf-8'
        )