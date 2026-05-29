__group__ = '85'
__authors__ = ['1747437', '1747026', '1744801']

import numpy as np
import utils
from scipy.spatial.distance import cdist
import millora1 # MILLORA 1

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
        self._init_options(options)  # DICT options
        self._init_X(X)

    def _init_X(self, X): 
        """Initialization of all pixels, sets X as an array of data in vector form (PxD)
            Args:
                X (list or np.array): list(matrix) of all pixel values
                    if matrix has more than 2 dimensions, the dimensionality of the sample space is the length of
                    the last dimension
        """
        X_float = np.array(X,dtype = float)
        
        if X_float.ndim == 3:

            F, C, D = X_float.shape
            if self.options['segment']:
                # MILLORA 1
                clothes_mask = millora1.segmenta_roba(X_float)
                X_clothes = X_float[clothes_mask]
                if len(X_clothes) == 0:
                    self.X = X_float.reshape(F*C, D)
                else:
                    self.X = X_clothes.reshape(-1, D)
                # Fin MILLORA 1
            else:
                self.X = X_float.reshape(F*C, D)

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
        if 'llindar' not in options:
            options['llindar'] = 15
        if 'max_iter' not in options:
            options['max_iter'] = np.inf
        if 'uniquecol' not in options:
            options['uniquecol'] = False
        if 'fitting' not in options:
            options['fitting'] = 'WCD'  # within class distance.
        if 'segment' not in options:
            options['segment'] = False  # within class distance.
            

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
                un_po.append(punt)
                if len(un_po) == K: #quan els tenim tots finitto
                    break
            while len(un_po) < K:
                un_po.append(np.zeros((3)))
            self.centroids = np.array(un_po, dtype = float)
        if method == 'firstunics':
            un_po = []
            for punt in np.unique(self.X,axis=0):
                un_po.append(punt)
                if len(un_po) == K: #quan els tenim tots finitto
                    break
            while len(un_po) < K:
                un_po.append(np.zeros((3)))
            self.centroids = np.array(un_po, dtype = float)
        if method == 'random':
            indices = np.random.choice(N,K)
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
            if self.options['uniquecol']: #Millora agrupament colors
                pts_k = np.unique(self.X[self.labels == k],axis=0)
            else:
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
        # Abans
        # dist_mov = np.linalg.norm(self.centroids - self.old_centroids)
        # if dist_mov <= self.options['tolerance']:
        #     return True
        # return False
        # Fin Abans

        # Nou
        if self.centroids.shape != self.old_centroids.shape:
            return False
        dist_mov = np.linalg.norm(self.centroids - self.old_centroids)
        return dist_mov <= self.options['tolerance'] and self.num_iter != 0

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
        # Nou 
        # ===== Reset =====
        self.num_iter = 0
        self.centroids = None
        self.old_centroids = None
        # Fin Nou

        self._init_centroids()
        while not self.converges() and self.num_iter < self.options['max_iter']:
            self.get_labels()
            self.get_centroids()
            self.num_iter += 1

    def fitting(self):
        if self.options['fitting'] == 'WCD':
            return self.withinClassDistance()
        if self.options['fitting'] == 'ICD':
            return self.invInterClassDistance()
        if self.options['fitting'] == 'FISHER':
            return self.fisherDiscriminant()

    def withinClassDistance(self):
        """
         returns the within class distance of the current clustering
        """
        centr = self.centroids[self.labels]
        dist = self.X - centr
        quadr = np.sum(dist**2,axis=1)
        return np.mean(quadr)

    def invInterClassDistance(self):
        """
        returns the inter class distance of the current clustering
        """
        distances = []
        for i in range(len(self.centroids)):
            for j in range(i + 1, len(self.centroids)):
                diff = self.centroids[i] - self.centroids[j]
                dist = np.sum(diff ** 2)
                distances.append(dist)

        return 1/np.mean(distances)

    def fisherDiscriminant(self):
        """
        returns the fisher discriminant of the current clustering
        """
        return (1/self.invInterClassDistance()) / self.withinClassDistance()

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
        prevTolerance = self.options['tolerance']
        if self.options['tolerance'] < 10:
            self.options['tolerance'] = 10
        best = max_K
        self.K = 1
        self.num_iter = 0
        self.fit()
        prevfitting = self.fitting()
        for k in range(2, max_K + 1):
            self.K = k
            self.num_iter = 0
            self.fit()
            fitting = self.fitting()
            dec = 100 * (fitting / prevfitting)
            if (100 - dec) < self.options['llindar']:
                best = k-1
                break
            prevfitting = fitting
        self.K = best
        self.options['tolerance'] = prevTolerance
        return best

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
    labels = []
    for col in colors_cen:
      labels.append(utils.colors[col])  

    #labels = list(set(labels)) # MILLORA 2. Elimina duplictas

    return labels