import numpy as np
from sklearn.decomposition import PCA
import os
import torch
import json

def calculate_ocnna_relevance(activation_matrix):
    # 1. Energía (Frobenius) - Siempre positiva
    f_norm = np.linalg.norm(activation_matrix, ord='fro')
    
    # 2. Coeficiente de Variación SEGURO
    mean_activation = np.mean(activation_matrix, axis=0)
    std_activation = np.std(activation_matrix, axis=0)
    
    # Añadimos un epsilon (1e-5) para proteger divisiones por números microscópicos
    # Y aplicamos np.abs() para evitar coeficientes negativos
    epsilon = 1e-5
    cv_per_voxel = std_activation / (np.abs(mean_activation) + epsilon)
    
    # Si el vóxel está completamente muerto (std y mean son 0), forzamos CV a 0
    cv_per_voxel[nan_mask := np.isnan(cv_per_voxel)] = 0.0
    
    mean_cv = np.mean(cv_per_voxel)

    # 3. PCA
    try:
        n_comp = min(min(activation_matrix.shape), 5) 
        pca = PCA(n_components=n_comp)
        pca.fit(activation_matrix)
        variance_explained = np.sum(pca.explained_variance_ratio_)
    except Exception:
        variance_explained = 0.0

    # Ponderación OCNNA Estabilizada (Todos los términos serán >= 0)
    relevance_score = f_norm * (1.0 + mean_cv) * variance_explained
    return relevance_score

# Supongamos que 'tensor_capa' es tu matriz de activaciones ya cargada
# Dimensiones: (N_imagenes, M_filtros, 30, 25, 20)

base_path = "verse19/simplification/"
output_path = "verse19/output_simplification"
layers = os.listdir(base_path)
dict_results = {}

for l in layers:
    print(f"Evaluando {l}")
    tensor_array = []
    weights_files = os.listdir(os.path.join(base_path, l))
    for wf in weights_files:
        new_path = os.path.join(base_path, l, wf)
        tensor_array.append(torch.load(new_path))


    tensor = torch.cat(tensor_array, dim=0)

    N, M, D, H, W = tensor.shape 
    V = D * H * W  # 15,000 vóxeles (características espaciales)

    # Aquí guardaremos el score final de OCNNA para cada una de las M neuronas
    scores_relevancia_capa = []

    for m in range(M):
        # 1. Extraer y aplanar: Pasamos de (N, 30, 25, 20) -> (N, 15000)
        X_m_tensor = tensor[:, m, :, :, :].reshape(N, V)
        X_m = X_m_tensor.cpu().numpy()
        scores_relevancia_capa.append(calculate_ocnna_relevance(X_m))


    # 'scores_relevancia_capa' ahora contiene M elementos (uno por neurona)
    print(f"Evaluación completada para {l}. Total de neuronas medidas: {len(scores_relevancia_capa)}")
    dict_results[l] = scores_relevancia_capa

with open(os.path.join(output_path, 'validation_metrics.json'), 'w') as f:
    f.write(json.dumps(dict_results, indent=4, ensure_ascii=False))