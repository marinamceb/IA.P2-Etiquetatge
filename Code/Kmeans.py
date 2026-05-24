__group__ = '85'
__authors__ = ['1747437', '1747026', '1744801']

import numpy as np
import utils
from scipy.spatial.distance import cdist
import cv2 # MILLORA 1

class KMeans:

    def __init__(self, X, K=1, options=None):
        """
         Constructor of KMeans class
             Args:
                 K (int): Number of cluster
                 options (dict): dictionary with options
            """
        self.num_iter = 0
        self.K = K
        self._init_X(X)
        self._init_options(options)  # DICT options

    def _init_X(self, X):
        """Initialization of all pixels, sets X as an array of data in vector form (PxD)
            Args:
                X (list or np.array): list(matrix) of all pixel values
                    if matrix has more than 2 dimensions, the dimensionality of the sample space is the length of
                    the last dimension
        """
        X_float = np.array(X,dtype = float)
        
        if X_float.ndim == 3:
            # Abans:
            #F, C, D = X_float.shape

            #MILLORA 1:
            clothes_pixels = self.remove_skin(X_float)

        # Abans:    
        #self.X = X_float.reshape(F*C, D)

        #MILLORA 1:
        self.X = clothes_pixels.reshape(-1, 3).astype(float)

    def _init_options(self, options=None):
        """
        Initialization of options in case some fields are left undefined
        Args:
            options (dict): dictionary with options
        """
        if options is None:
            options = {}
        if 'km_init' not in options:
            options['km_init'] = 'first'
        if 'verbose' not in options:
            options['verbose'] = False
        if 'tolerance' not in options:
            options['tolerance'] = 0
        if 'max_iter' not in options:
            options['max_iter'] = np.inf
        if 'fitting' not in options:
            options['fitting'] = 'WCD'  # within class distance.
            

        # If your methods need any other parameter you can add it to the options dictionary
        self.options = options

        #############################################################
        ##  THIS FUNCTION CAN BE MODIFIED FROM THIS POINT, if needed
        #############################################################

    def _init_centroids(self):
        """
        Initialization of centroids
        """
        N, D = self.X.shape
        K = self.K
        self.old_centroids = np.zeros((K,D))
        
        method = self.options['km_init'].lower()
        
        if method == 'first':
            un_po = []
            for punt in self.X:
                if not any(np.array_equal(punt,up) for up in un_po): #no esta a la array el punt l'afegeix
                    un_po.append(punt)
                if len(un_po) == K: #quan els tenim tots finitto
                    break
            self.centroids = np.array(un_po, dtype = float)
        if method == 'random':
            indices = np.random.choice(N,K, replace = False)
            self.centroids = self.X[indices].copy().astype(float)
        if method == 'custom':
            min_val = np.min(self.X, axis=0)
            max_val = np.max(self.X, axis=0)
            self.centroids = np.linspace(min_val, max_val, K).astype(float)

    def get_labels(self):
        """
        Calculates the closest centroid of all points in X and assigns each point to the closest centroid
        """
        dist = distance(self.X, self.centroids)
        self.labels = np.argmin(dist,axis=1)

    def get_centroids(self):
        """
        Calculates coordinates of centroids based on the coordinates of all the points assigned to the centroid
        """
        self.old_centroids = self.centroids.copy()
        K = self.K
        D = self.X.shape[1]
        new_cen = np.zeros((K,D))
        for k in range(K):
            pts_k = self.X[self.labels == k]
            
            if len(pts_k) > 0:
                new_cen[k] = np.mean(pts_k, axis= 0)
            else:
                new_cen[k] = self.old_centroids[k]
        self.centroids = new_cen

    def converges(self):
        """
        Checks if there is a difference between current and old centroids
        """
        if self.old_centroids is None:
            return False
        dist_mov = np.linalg.norm(self.centroids - self.old_centroids)
        if dist_mov <= self.options['tolerance']:
            return True
        return False

    def fit(self):
        """
        Runs K-Means algorithm until it converges or until the number of iterations is smaller
        than the maximum number of iterations.
        
        fit: Funció que executa l’algorisme K-Means i itera sobre els passos vists a la figura 2, que
són:
1. Per a cada punt de la imatge, troba quin és el centroide més proper.
2. Calcula nous centroides utilitzant la funció get_centroids
3. Augmenta en 1 el nombre d’iteracions
4. Comprova si convergeix, en cas de no fer-ho torna al primer pas.

        """
        self._init_centroids()
        while not self.converges() and self.num_iter < self.options['max_iter']:
            self.get_labels()
            self.get_centroids()
            self.num_iter += 1

    def withinClassDistance(self):
        """
         returns the within class distance of the current clustering
        """
        centr = self.centroids[self.labels]
        dist = self.X - centr
        quadr = np.sum(dist**2,axis=1)
        self.options['WCD'] = np.mean(quadr)
        return self.options['WCD']

    def find_bestK(self, max_K):
        """
         sets the best k analysing the results up to 'max_K' clusters
         
         Funció que pertany a la classe KMeans i pren com a entrada un número, max_K,
que indica la màxima K que s’analitzarà. Executa l’algorisme K-Means per a cada K
des de 2 fins a max_K sobre les dades en les quals s’ha inicialitzat l’objecte KMeans.
Per a cada K calcula el valor de WCD que haurà d’anar decreixent a mesura que K
augmenta. Aleshores calcularem el percentatge de decrement de WCD per a cada K,
de la següent manera:
%DECk = 100
W CDk
W CDk−1
(2)
On W CDk és la WCD sobre el resultat del K-Means amb nombre de classes K. Ens
quedarem amb la K que passi d’un decrement alt a un decrement estabilitzat. Per
tant, en el moment que 100− %DECk+1 sigui més petit que un llindar (per exemple el
20%) aleshores agafarem aquesta K com a K ideal i s’actualitzarà al camp K. En cas de
no trobar-ne cap hi posarà max_K. Podeu ajustar millor aquest llindar de forma global.
        """
        i = 2
        wcd_val = []
        for k in range(1, max_K + 1):
            self.K = k
            self.num_iter = 0
            self.fit()
            wcd_val.append(self.withinClassDistance())
        llindar = 20
        best = max_K
        for i in range(1,len(wcd_val)):
            dec = 100 * (wcd_val[i] / wcd_val[i-1])
            if (100 - dec) < llindar:
                best = i
                break
        self.K = best
        return self.K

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


def distance(X, C):
    """
    Calculates the distance between each pixel and each centroid
    Args:
        X (numpy array): PxD 1st set of data points (usually data points)
        C (numpy array): KxD 2nd set of data points (usually cluster centroids points)

    Returns:
        dist: PxK numpy array position ij is the distance between the
        i-th point of the first set an the j-th point of the second set
    """

    return cdist(X, C, metric = 'euclidean')

def get_colors(centroids):
    """
    for each row of the numpy matrix 'centroids' returns the color label following the 11 basic colors as a LIST
    Args:
        centroids (numpy array): KxD 1st set of data points (usually centroid points)

    Returns:
        labels: list of K labels corresponding to one of the 11 basic colors
    """
    prob = utils.get_color_prob(centroids)
    colors_cen = np.argmax(prob,axis=1)
    pi = []
    for col in colors_cen:
      pi.append(utils.colors[col])  
    return pi

