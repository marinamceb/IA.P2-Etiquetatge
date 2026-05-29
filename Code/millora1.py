__group__ = '85'
__authors__ = ['1747437', '1747026', '1744801']

import numpy as np
from scipy.spatial.distance import cdist
import mediapipe as mp
from mediapipe.tasks.python import vision # Tasca de visió per computador
from mediapipe.tasks.python import BaseOptions # Permet llegir el model que s'usarà
import cv2   

def segmenta_roba(image): # Si a la imatge hi ha un model, segmenta la roba amb Multi-Class Selfie Segmentation
    # ===== 1- CONFIGURAR EL IMAGESEGMENTER ===== 
    options = vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path="./models/selfie_multiclass_256x256.tflite"), # Multi-Class Selfie Segmentation Model
        output_category_mask=True, # Permet retornar una màscara 
        running_mode=vision.RunningMode.IMAGE # Permet usar una imatge com entrada
    )
    segmenter = vision.ImageSegmenter.create_from_options(options) # Passa les opcions al segmentador
      
    # ===== 2- CREAR IMATGE MEDIAPIPE =====
    img_uint8 = image.astype(np.uint8)
    mp_img = mp.Image(
         image_format = mp.ImageFormat.SRGB, 
         data = img_uint8
    )

    # ===== 3- APLICAR EL SEGMENTADOR =====
    segmentation_result = segmenter.segment(mp_img)
    category_mask = segmentation_result.category_mask.numpy_view() # Aplica sobre cada píxel la categoria a la que pertany (roba=4)
    clothes_mask = (category_mask == 4) # Crea una màscara booleana sobre els píxels on True=roba i False=altres
    clothes_mask = np.squeeze(clothes_mask) # Transforma les dimensions de clothes_mask per poder aplicar la màscara a la imatge original
    return clothes_mask