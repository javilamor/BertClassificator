from load_bert import Bert
from load_sentences import Sentences 
from manage_sentences import Manage
from fine_tunning_bert import Train as tra
from load_local_model import LocalModel
from infrastructure.enums import Mappers, Languages
import infrastructure.constants as ct
import os
from pathlib import Path
import transformers
os.environ["TOKENIZERS_PARALLELISM"] = "false"



def Predict(modelPath: str):
    """
    Carrega un model entrenat i executa l'anàlisi sobre el conjunt de test guardat.
    """
    print("\n--- INICIANT MÒDUL DE PREDICCIÓ I ANÀLISI ---")

    # 1. Carregar les dades de Test des del disc
    manage = Manage() 
    try:
        # dataset guardat al final de l'entrenament (SaveTestDatasetToDisk)
        dataset_test = manage.GetDatasetTestFromDisk()
        print(f"Dataset de test recuperat: {len(dataset_test)} registres.")
    except Exception as e:
        print(f"Error: No s'ha trobat el dataset de test. Has entrenat primer? {e}")
        return

    # 2. Carregar el Model Local
    localModel = LocalModel(modelPath)
    localModel.LoadModel()
    
    # 3. Configurar les etiquetes
    # Intentar carregar la config del model. Si falla, el LocalModel gestionarà l'error.
    localModel.LoadPredictionMode() 

    # 4. Assignar el dataset i generar l'anàlisi
    localModel.SetTestDataset(dataset_test)
    
    # Generarà les matrius de confusió i el classification report
    localModel.GenerateMultiLabelAnalysis(threshold=0.5)


def Train(outputModelPath: str):
    """
    Executa tot el pipeline d'entrenament: Càrrega -> ETL -> Tokenització -> Fine-Tuning -> Guardat.
    """
    print("\n--- INICIANT MÒDUL D'ENTRENAMENT ---")

    # 1. Selecció d'Idioma i Validació
    lang = ChooseLanguage()
    CheckFolders(lang)
    
    # Obtenir la ruta del fitxer d'entrenament (CSV/TSV)
    pathFile = Mappers.FromLanguagePathFile(lang.name)
    
    # 2. Càrregar de Dades
    loader = Sentences(pathFile)
    loader.LoadData()
    df = loader.GetDataFrame()

    if df is None:
        print("Aturant: El DataFrame està buit.")
        return

    # 3. Gestió i Preprocessament
    manage = Manage(df)
    # Convertir strings a llistes
    manage.FormatLabels()        
    # Netejar de text (URL, html...)
    manage.PreprocessSentences() 
    # Detectar etiquetes úniques
    manage.SetLabels()           
    
    # Guardar el mapa d'etiquetes (id2label)
    manage.SaveLabelsToJson() 
    
    # Split
    manage.SplitData()

    totalLabels = manage.GetCountLabels()
    print(f"Total Etiquetes detectades: {totalLabels}")

    # 4. Preparar el Model BERT
    bert = Bert(lang, totalLabels, manage.GetLabelToId())
    bert.LoadModel()
    
    # Aplicar tokenització i vectors Multi-Hot
    bert.ApplyTransformationToDataFrame(manage)
    

    # 5. Fine-Tuning (Entrenament)
    # Passar el dataset processat (bert.datasetFinal)
    trainer =  tra(bert.datasetFinal, bert.model, bert.tokenizer)
    
    # Llançar l'entrenament
    trainer.RunTraining(outputModelPath)
    
    # 6. Guardar el Test Set per a l'avaluació posterior
    #trainer.SaveTestDatasetToDisk()


def ChooseLanguage() -> Languages:
    """
    Menú per seleccionar l'idioma.
    """
    print("\n--- SELECCIÓ D'IDIOMA ---")
    print("1. Català")
    print("2. Español")
    
    selection = input('Select language ID: ')

    try:
        lang = Mappers.FromLanguageEnum(selection)
        print(f"Idioma seleccionat: {lang.name}")
        return lang
    except Exception as e:
        print(f"Opció invàlida. Error: {e}")
        sys.exit()

def CheckFolders(lang: Languages):
    """
    Verifica que els fitxers d'entrada i les carpetes de sortida existeixen.
    """
    # Verificar fitxers d'entrada
    if lang == Languages.CATALA and not os.path.exists(ct.catalanSentences):
        raise FileNotFoundError(f"Error: No existeix l'arxiu de frases en català a: {ct.catalanSentences}")
    
    if lang == Languages.CASTELLA and not os.path.exists(ct.spanishSentences):
        raise FileNotFoundError(f"Error: No existeix l'arxiu de frases en castellà a: {ct.spanishSentences}")

    # Crear carpetes de sortida
    paths_to_check = [ct.outputModelPath, ct.trainedModePath]
    
    for path_str in paths_to_check:
        path = Path(path_str)
        if not path.exists():
            print(f"Creant directori: {path}")
            path.mkdir(parents=True, exist_ok=True)


if __name__ == '__main__':
    # Ruta on es guardarà (o es llegirà) el model final
    pathLocalModel = "./el-meu-model-final-catala"
    print(transformers.__version__)

    print("\n==============================")
    print("   PIPELINE DE NLP MULTI-LABEL")
    print("==============================")
    print("T. Train (Entrenar model)")
    print("P. Predict & Analyze (Avaluar model)")
    print("==============================")
    
    action_selection = input('Selecciona acció (T/P): ').strip().upper()

    try:
        if action_selection == "T":
            Train(pathLocalModel)
        elif action_selection == "P":
            Predict(pathLocalModel)
        else:
            print("Opció no reconeguda. Tancant.")
            
    except KeyboardInterrupt:
        print("\n Execució interrompuda per l'usuari.")
    except Exception as e:
        print(f"\n ERROR NO CONTROLAT: {e}")
        import traceback
        traceback.print_exc()