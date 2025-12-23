import os

# Constants
trainedModePath = "/home/jordiavila/tfm/trained-model/"
DatasetPath = "/home/jordiavila/tfm/trained-model/dataset"
LabelsPath = "/home/jordiavila/tfm/trained-model/dataset/labels.json"
outputModelPath = "/home/jordiavila/tfm/output-model/"
FinalModelPath = "/home/jordiavila/tfm/el-meu-model-final/"
catalanOneClassificationSentences = "/home/jordiavila/tfm/bert/src/files/FrasesSintetiquesUnaClassificacio.tsv"
catalanTwoClassificationSentences = "/home/jordiavila/tfm/bert/src/files/FrasesSintetiquesCatalaDobleClassificacio.tsv"
catalanSentences = "/home/jordiavila/tfm/synthetic-data/Synthetic Data/ResultApi/catalan/SenseRepetits.tsv"
spanishSentences = "/home/jordiavila/tfm/synthetic-data/Synthetic Data/ResultApi/spanish/SinRepetidos.tsv"
testSentences = "/home/jordiavila/tfm/bert/src/files/test.txt"
imagesConfusionMatrix = "/home/jordiavila/tfm/bert/matrixConfusion/"
apiModelPath = "/home/jordiavila/tfm/api/api/model/"
defaultSentences = catalanOneClassificationSentences