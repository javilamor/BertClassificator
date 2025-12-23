from enum import Enum
import infrastructure.constants
import os

class Languages(Enum):
    DEFAULT=0
    CATALA=1
    CASTELLA=2
    ANGLES=3

class Mappers():

    @staticmethod
    def FromLanguageEnum(select):
        if select=="1":
            return Languages.CATALA
        if select=="2":
            return Languages.CASTELLA
        return Languages.DEFAULT
    
    @staticmethod
    def FromLanguagePathFile(select):
        
        if select==Languages.CATALA.name:
            return infrastructure.constants.catalanSentences
        if select==Languages.CASTELLA.name:
            return infrastructure.constants.spanishSentences
       
        return infrastructure.constants.catalanSentences