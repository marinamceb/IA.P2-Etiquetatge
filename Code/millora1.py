__group__ = '85'
__authors__ = ['1747437', '1747026', '1744801']

import numpy as np
from scipy.spatial.distance import cdist
import cv2 

def remove_skin(self, img): # MILLORA 1
        """
        Elimina els píxels corresponents a la pell amb l’objectiu de conservar únicament 
        els píxels de la peça de roba abans d’aplicar l’algorisme K-Means. El procés es 
        divideix en les següents etapes:

        1. Selecció de la zona central de la imatge:
        Les peces de roba acostumen a estar situades a la part central de la imatge. 
        Per aquest motiu, es realitza un retall de la regió central per reduir la 
        presència de soroll visual i de regions poc rellevants a l'hora de determinar
        el color predominant.

        2. Conversió de l’espai de color RGB a YCrCb:
        La detecció de tons de pell és millor en l’espai YCrCb que en RGB, ja que els 
        valors cromàtics de la pell es distribueixen dins d’uns rangs més estables.

        3. Definició d’un rang de colors de pell:
        S’estableixen uns límits inferiors i superiors dins l’espai YCrCb per identificar 
        els píxels que poden correspondre a tons de pell.

        4. Generació de la màscara binària:
        Mitjançant la funció cv2.inRange(), es crea una màscara binària on:
            - 255 indica píxels classificats com a pell
            - 0 indica píxels no classificats com a pell

        5. Extracció dels píxels de la roba:
        Finalment, es seleccionen únicament els píxels que no han estat classificats com 
        a pell, obtenint així una representació més precisa dels colors de la peça de roba.
        """

        # ===== 1- CENTRAR PÍXELS =====
        h, w, c = img.shape # Obté les mides de la imatge (h = alçada; w = amplada; c = canals en RGB = 3). 
        img_centre = img[
            int(h * 0.15):int(h * 0.85),
            int(w * 0.15):int(w * 0.85)
        ] # Passa l'array inicial de la imatge a només la zona central, disminuint l'alçada i l'amplada. 

        # ===== 2- CONVERSIÓ A YCrCb =====
        img_ycrcb = cv2.cvtColor(
            img_centre.astype(np.uint8),
            cv2.COLOR_RGB2YCrCb
        ) # Converteix l'espai de color de l'array img_centre de RGB a YCrCb. 

        # ===== 3- RANG DE PELL =====
        lower = np.array([0, 133, 77], dtype=np.uint8) # Límit inferior
        upper = np.array([255, 173, 127], dtype=np.uint8) # Límit superior

        # ===== 4- MÀSCARA DE PELL =====
        skin_mask = cv2.inRange(
            img_ycrcb,
            lower,
            upper
        ) # La funció cv2.inRange genera l'array segons si el valor es passa o no d'algun dels límits.
        # Com que es treballa amb np.uint8, el valor màxim ("true") és el 255 i el mínim ("false") el 0. 

        # ===== 5- PÍXELS DE NOMÉS ROBA =====
        clothes_pixels = img_centre[skin_mask == 0]
        
        return clothes_pixels
    
def remove_background(self, img): # MILLORA 1
    """
    Elimina els píxels corresponents al fons de la imatge per no analitzar-los a l'hora
    de fer el K-means per classificar la imatge per color. 
    """
    # Passa de RGB a HSV per poder distingir millor el color blanc
    img_uint8 = img.astype(np.uint8)
    hsv=cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV)

    # Defineix el rang de colors que poden ser color de fons
    lower=np.array([0,0,200])
    upper=np.array([180,40,255])

    # Determina la màscara dels píxels que són fons
    background_mask = cv2.inRange(hsv,lower,upper)

    # Inverteix la màscara per quedar-se amb els píxels que NO són fons
    no_background = img[background_mask == 0]

    return no_background

