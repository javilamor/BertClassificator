import pandas as pd
import csv
import os

class Sentences:
    """
    Classe encarregada de la I/O (Entrada/Sortida): Càrrega de fitxers TSV/CSV.
    """

    def __init__(self, path: str):
        """
        Inicialitza el carregador amb la ruta del fitxer.
        
        Args:
            path (str): Ruta al fitxer de dades.
        """
        self.path = path
        self.df = None
        self.testDf = None

    def LoadData(self):
        """
        Llegeix un fitxer TSV d'entrenament (frase + etiquetes) i el carrega en un DataFrame.
        """
        print(f"Carregant dades des de: {self.path}...")
        
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"Error: El fitxer {self.path} no existeix.")

        try:
            # Llegir el fitxer TSV amb pandas
            self.df = pd.read_csv(
                self.path, 
                sep='\t', 
                header=None, 
                names=['sentence', 'label_str'],
                quoting=csv.QUOTE_NONE 
            )
            
            print(f" S'han carregat {len(self.df)} línies correctament.")
            return self.df
            
        except Exception as e:
            print(f" ERROR CRÍTIC llegint el fitxer: {e}")
            return None

    def GetDataFrame(self) -> pd.DataFrame:
        """
        Retorna el DataFrame principal carregat.
        """
        return self.df
    
    def LoadTestSentences(self):
        """
        Carrega un fitxer que NOMÉS conté frases (per a inferència/test sense etiquetes).
        """
        print(f" Carregant dades de test des de: {self.path}...")
        
        if not os.path.exists(self.path):
            raise FileNotFoundError(f" Error: El fitxer {self.path} no existeix.")

        try:
            self.testDf = pd.read_csv(
                self.path, 
                sep='\t', 
                header=None, 
                names=['sentence'],
                quoting=csv.QUOTE_NONE
            )
            print(f" S'han carregat {len(self.testDf)} frases de test.")
            
        except Exception as e:
            print(f" ERROR CRÍTIC llegint el fitxer de test: {e}")

    def GetTestDataFrame(self) -> pd.DataFrame:
        """
        Retorna el DataFrame de test.
        """
        return self.testDf