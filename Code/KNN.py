__authors__ = ['1747437', '1747026', '1744801']
__group__ = '85'

import numpy as np
import math
import operator
from scipy.spatial.distance import cdist


class KNN:
    def __init__(self, train_data, labels):
        self._init_train(train_data)
        self.labels = np.array(labels)
        #############################################################
        ##  THIS FUNCTION CAN BE MODIFIED FROM THIS POINT, if needed
        #############################################################

    def _init_train(self, train_data):
        """
        initializes the train data
        :param train_data: PxMxNx3 matrix corresponding to P color images
        :return: assigns the train set to the matrix self.train_data shaped as PxD (P points in a D dimensional space)
        """

        train_data = train_data.astype(float) # Pasa los datos de las imagenes a float, por si no lo están
        P = train_data.shape[0] # Mira cuántas imagenes hay en el train_data (mira la primera dimensión, que en PxMxNx3 es P)
        self.train_data = train_data.reshape(P, -1) # Hace que la PxMxNx3 sea una PxD (una fila por imagen, 3 elementos de cada fila por píxel (R,G,B))

        # Ejemplo del resultado: 
        # train_data[0] = [(R,G,B), (R,G,B), ... , (R,G,B)] --> Cada (R,G,B) representa cada uno de los 4800 píxeles de la imagen [0]. 


    def get_k_neighbours(self, test_data, k):
        """
        given a test_data matrix calculates de k nearest neighbours at each point (row) of test_data on self.neighbors
        :param test_data: array that has to be shaped to a NxD matrix (N points in a D dimensional space)
        :param k: the number of neighbors to look at
        :return: the matrix self.neighbors is created (NxK)
                 the ij-th entry is the j-th nearest train point to the i-th test point
        """
        # 1- Canvia les dimensions de les imatges de la mateixa manera que ho hem fet amb el conjunt d’entrenament. (test_data)
        test_data = test_data.astype(float)
        N = test_data.shape[0] 
        test_data = test_data.reshape(N, -1) 

        # 2- Calcula la distància entre les mostres del test_data i les del train_data.
        # cdist(punts_src, punts_dst, metric='euclidean')
        distancies = cdist(test_data, self.train_data, metric='euclidean')
        L = np.argsort(distancies, axis=1)[:, :k] # ordena les distancies i guarda els índexs dels 'k' elements més propers al test_data

        # 3- Guarda a la variable de classe self.neighbors les K etiquetes de les imatges més pròximes per a cada mostra del test.
        self.neighbors = self.labels[L] # guarda les etiquetes (labels) del train_data veí del test_data

       
    def get_class(self):
        """
        Get the class by maximum voting
        :return: 1 array of Nx1 elements. For each of the rows in self.neighbors gets the most voted value
                (i.e. the class at which that row belongs)
        """
        
        #### Esto funciona PEEEEEROOOOO en caso de empate el test lo ordena según cuál está antes en el neighbours, el argmax hace otra cosa asiq cambié eso :))
        # class_labels = [] # inicialitza l'array
        # num_imatges = self.neighbors.shape[0]

        # for i in range(num_imatges): # per cada fila de la matriu
        #     etiquetes, freq = np.unique(self.neighbors[i], return_counts=True) # selecciona cada etiqueta i quants cops surt als veïns de cada imatge
        #     class_labels.append(etiquetes[np.argmax(freq)]) # selecciona la etiqueta amb major freqüència i ho guarda a class_labels 
        
        # return np.array(class_labels)

        class_labels = [] # inicialitza la llista
        num_imatges = self.neighbors.shape[0] 

        for i in range(num_imatges): # per cada fila de la matriu
            etiquetes = self.neighbors[i] 
            freq = {}
            for etiqueta in etiquetes: # fa un diccionari amb cada etiqueta del veí de la respectiva imatge i la seva freq {etiqueta:freq}
                if etiqueta not in freq:
                    freq[etiqueta] = 1
                else:
                    freq[etiqueta] += 1
            classes = [etiqueta for etiqueta in etiquetes if freq[etiqueta] == max(freq.values())] # agafa les possibles classes (la que més es repeteix, o LES que més es repeteixen en cas d'empat)
            class_labels.append(classes[0]) # selecciona la etiqueta amb major freqüència i ho guarda a class_labels 
        
        return np.array(class_labels) 
        
       
    def predict(self, test_data, k):
        """
        predicts the class at which each element in test_data belongs to
        :param test_data: array that has to be shaped to a NxD matrix (N points in a D dimensional space)
        :param k: the number of neighbors to look at
        :return: the output form get_class a Nx1 vector with the predicted shape for each test image
        """

        self.get_k_neighbours(test_data, k)
        return self.get_class()
