__group__ = '85'
__authors__ = ['1747437', '1747026', '1744801']

from utils_data import *
from Kmeans import *
from KNN import *
import time
import matplotlib.pyplot as plt

def retrieval_by_colour(images,labels,query,percentatge = None):
    if type(query) == list:
        query = query
    else:
        query = [query]
    match = []
    
    for i, lab in enumerate(labels):
        if all(color in lab for color in query):
            ding = 0
            
            if percentatge is not None:
                ding = sum(percentatges[i].get(color,0) for color in query)
            match.append((i,ding))
    if percentatge is not None:
        match.sort(key=lambda x: x[1], reverse=True)
    return [images[ind] for ind, _ in match]
    
def retrieval_by_shape(images,labels,query,neighbours_labes = None):
    match = []
        
    for i in range(len(labels)):
        if labels[i] == query:
            ding = 0
            
            if neighbours_labes is not None:
                vecinos = list(neighbours_labes[i])
                coincidencia = vecinos.count(query)
                ding =(coincidencia/len(vecinos)) * 100
            match.append((i,ding))
    if neighbours_labes is not None:
        match.sort(key=lambda x: x[1], reverse=True)
    return [images[ind] for ind, _ in match]

def retrieval_combined(images,clabels,slabels,cquery,squery,neighbours_labes = None,percentatge = None):
    combined_results = []
    if type(cquery) == list:
        cquery = cquery
    else:
        cquery = [cquery]

    for i in range(len(images)):
        shape_ok = (slabels[i] == squery)
        color_ok = all(c in clabels[i] for c in cquery)
        
        if shape_ok and color_ok:
            score = 0
            if neighbours_labes is not None:
                score += list(neighbours_labes[i]).count(squery) / len(neighbours_labes[i])
            if percentatge is not None:
                score += sum(percentatge[i].get(c, 0) for c in query_color) / 100
            
            combined_results.append((images[i], score))
            
    combined_results.sort(key=lambda x: x[1], reverse=True)
    return [item[0] for item in combined_results]

def get_shape_accuracy(knn_labels, gt_labels):
    coincidencias = sum(1 for pred, gt in zip(knn_labels, gt_labels) if pred == gt)
    
    accuracy = (coincidencias / len(gt_labels)) * 100
    return accuracy

def Get_color_accuracy(predicted_labels, gt_labels):
    score = 0.0
    num_images = len(predicted_labels)
    if num_images == 0:
        return 0.0
    for i in range(num_images):
        pred_set = set(predicted_labels[i])
        gt_set = set(gt_labels[i])
        interseccio = pred_set.intersection(gt_set)
        unio = pred_set.union(gt_set)
        if len(unio) > 0:
            index = len(interseccio) / len(unio)
            score += index
    accuracy = (score / num_images) * 100
    return accuracy

def Kmean_statistics(km, Kmax):
    ks = list(range(2, Kmax + 1))
    
    fitting_values = []
    iterations = []
    execution_times = []
    
    for k in ks:
        km.K = k
        km.num_iter = 0  
        
        start_time = time.perf_counter()
        km.fit()
        end_time = time.perf_counter()
        
        fitting_values.append(km.fitting())
        iterations.append(km.num_iter)
        execution_times.append(end_time - start_time)
        
    plt.figure(figsize=(18, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(ks, fitting_values, marker='o', linestyle='-', color='royalblue', linewidth=2)
    plt.title(f'Fitting ({km.options['fitting']}) vs K', fontsize=12, fontweight='bold')
    plt.xlabel('Número de Clusters (K)', fontsize=10)
    plt.ylabel(f'{km.options['fitting']}', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.subplot(1, 3, 2)
    plt.plot(ks, iterations, marker='s', linestyle='-', color='forestgreen', linewidth=2)
    plt.title('Iteraciones hasta Convergencia vs K', fontsize=12, fontweight='bold')
    plt.xlabel('Número de Clusters (K)', fontsize=10)
    plt.ylabel('Iteraciones', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.subplot(1, 3, 3)
    plt.plot(ks, execution_times, marker='^', linestyle='-', color='crimson', linewidth=2)
    plt.title('Tiempo de Ejecución vs K', fontsize=12, fontweight='bold')
    plt.xlabel('Número de Clusters (K)', fontsize=10)
    plt.ylabel('Tiempo (segundos)', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':

    print("Carregant dataset...")
    # Load all the images and GT
    train_imgs, train_class_labels, train_color_labels, test_imgs, test_class_labels, \
        test_color_labels = read_dataset(root_folder='./images/', gt_json='./images/gt.json')

    # List with all the existent classes
    classes = list(set(list(train_class_labels) + list(test_class_labels)))

    # Load extended ground truth
    imgs, class_labels, color_labels, upper, lower, background = read_extended_dataset()
    cropped_images = crop_images(imgs, upper, lower)

    # You can start coding your functions here

    #Load grayscale dataset
    train_imgs_grayscale, train_class_labels_gray, _, test_imgs_grayscale, test_class_labels_gray, _ = read_dataset(
        root_folder='./images/', gt_json='./images/gt.json', with_color=False) 

    print("Dataset carregat.")

    num_test_images = len(test_imgs) # Hi ha 851 imatges 
    d = {}
    K=11

    # ===== TEST 1 - KMEANS STATISTICS =====
    d['km_init'] = 'random'
    d['fitting'] = 'WCD'
    d['llindar'] = 0

    image_data = train_imgs[0]
    kmeans = KMeans(image_data, K,d)  

    print("\n===== TEST 1 - KMean Statistics =====")
    print("Generant gràfiques de KMeans...")
    Kmean_statistics(kmeans, Kmax=10) 

    # ===== TEST 2 - COLOR ACCURACY =====

    print("\n===== TEST 2 - Get Color Accuracy =====")

    predicted_color_labels = []

    d['km_init'] = 'random'
    d['fitting'] = 'ICD'
    # d['llindar'] = 5
    # d['tolerance'] = 0

    # vals = []
    # for t in range(0,50+1,5):
    #     predicted_color_labels = []
    #     d['tolerance'] = t

    start_time = time.perf_counter()
    for i in range(num_test_images): 
        kmeans = KMeans(test_imgs[i], K, d)
        kmeans.find_bestK(K)
        kmeans.fit()
        labels = get_colors(kmeans.centroids)#[:len(test_color_labels[i])]
        predicted_color_labels.append(labels)
        print(f"Imatge {i+1}")
        print(f"Predicció: {labels}")
        print(f"Ground Truth: {test_color_labels[i]}")
        print(f"Accuracy: {Get_color_accuracy([labels], [test_color_labels[i]])}")
        # if kmeans.K >= 7:
        # if Get_color_accuracy([labels], [test_color_labels[i]]) < 101:
            # visualize_k_means(kmeans, test_imgs[i].shape)
        print()
    color_accuracy = Get_color_accuracy(predicted_color_labels, test_color_labels[:num_test_images])
    end_time = time.perf_counter()
    print(f"Color Accuracy: {color_accuracy:.2f}%\t Total time: {end_time-start_time}")

    #     vals.append(color_accuracy)
    # plt.plot(range(0,50+1,5), vals)
    # plt.title('Accuracy by llindar', fontsize=12, fontweight='bold')
    # plt.xlabel('Llindar', fontsize=10)
    # plt.ylabel('Accuracy', fontsize=10)
    # plt.show()

    # ===== TEST 3 - SHAPE ACCURACY =====

    print("\n===== TEST 3 - Get Shape Accuracy =====")
    
    knn = KNN(train_imgs_grayscale, train_class_labels)
    k = 9
    predicted_shapes = []
    
    for i in range(num_test_images):
        pred = knn.predict(np.array([test_imgs_grayscale[i]]), k=k)[0]
        predicted_shapes.append(pred)

        print(f"Imatge {i+1}")
        print(f"Predicció: {pred}")
        print(f"Ground Truth: {test_class_labels[i]}")
        if pred != test_class_labels[i]:
            visualize_retrieval([test_imgs[i]], 1, [f"Predict:{pred} \t Truth: {test_class_labels[i]}"])
        print()

    shape_accuracy = get_shape_accuracy(predicted_shapes, test_class_labels[:num_test_images])
    print(f"Shape Accuracy: {shape_accuracy:.2f}%")

    # ===== TEST 4 - RETRIEVAL BY COLOUR =====

    print("\n===== TEST 4 - Retrieval by Colour =====")

    query_color = ['Red', 'Orange', 'Brown', 'Yellow', 'Green', 'Blue', 'Purple', 'Pink', 'Black', 'Grey', 'White']

    for c in query_color:
        retrieval_results = retrieval_by_colour(test_imgs[:num_test_images], predicted_color_labels, c)
        print(f"S'han trobat {len(retrieval_results)} imatges amb el color {c}")

        if len(retrieval_results) > 0:
            visualize_retrieval(retrieval_results, topN=10, title=f"Color query: {c}")

    # ===== TEST 5 - RETRIEVAL BY SHAPE =====

    print("\n===== TEST 5 - Retrieval by Shape =====")

    query_shape = ['Heels', 'Flip Flops', 'Jeans', 'Shorts', 'Shirts', 'Handbags', 'Sandals', 'Dresses', 'Socks']

    for s in query_shape:
        retrieval_results = retrieval_by_shape(test_imgs[:num_test_images], predicted_shapes, s)
        print(f"S'han trobat {len(retrieval_results)} imatges de tipus {s}")
    
        if len(retrieval_results) > 0:
            visualize_retrieval(retrieval_results, topN=10, title=f"Shape query: {s}")

    # ===== TEST 6 - COMBINED RETRIEVAL =====

    print("\n===== TEST 6 - Combined Retrieval =====")

    for c in query_color:
        for s in query_shape:
            combined = retrieval_combined(test_imgs[:num_test_images], predicted_color_labels, predicted_shapes, c, s)
            print(f"S'han trobat {len(combined)} resultats: Shape={s} + Color={c}")
            
            if len(combined) > 0:
                visualize_retrieval(combined, topN=10, title=f"Shape={s} + Color={c}")
    
    # ===== FINAL =====
    print("\nExecució completada correctament.\n")