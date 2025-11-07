import random
import math
import numpy as np

def calculer_distance_totale(solution, matrice_distances):
    """Calcule la distance totale d'un parcours"""
    distance = 0
    for i in range(len(solution) - 1):
        distance += matrice_distances[solution[i]][solution[i + 1]]
    distance += matrice_distances[solution[-1]][solution[0]]  # retour à la ville de départ
    return distance


def creer_solution_aleatoire(n):
    """Crée une permutation aléatoire représentant un parcours"""
    solution = list(range(n))
    random.shuffle(solution)
    return solution


def calculer_vitesse(pbest, gbest, particule):
    """Calcule les swaps (vitesse) nécessaires pour rapprocher une particule de pbest et gbest"""
    swaps = []
    for i in range(len(particule)):
        if particule[i] != gbest[i]:
            j = particule.index(gbest[i])
            swaps.append((i, j))
            particule[i], particule[j] = particule[j], particule[i]
    return swaps


def appliquer_vitesse(solution, swaps):
    """Applique les swaps à une solution pour mettre à jour la position"""
    for i, j in swaps:
        solution[i], solution[j] = solution[j], solution[i]
    return solution


def PSO_TSP(matrice_distances, nb_particules=50, iterations=500, w=0.8, c1=1.5, c2=1.5):
    """
    Implémentation de l'algorithme PSO pour le TSP
    - w : inertie
    - c1 : coefficient d'attraction vers pbest
    - c2 : coefficient d'attraction vers gbest
    """
    n_villes = len(matrice_distances)
    particules = [creer_solution_aleatoire(n_villes) for _ in range(nb_particules)]
    
    pbest = particules.copy()
    pbest_distances = [calculer_distance_totale(p, matrice_distances) for p in particules]
    
    gbest = pbest[np.argmin(pbest_distances)].copy()
    gbest_distance = min(pbest_distances)
    
    historique = []

    print("=== ALGORITHME PSO POUR LE TSP ===")
    print(f"Nombre de particules : {nb_particules}")
    print(f"Nombre d’itérations : {iterations}")
    print(f"Distance initiale : {gbest_distance:.2f}")

    for it in range(iterations):
        for i in range(nb_particules):
            # Génération de vitesses vers pbest et gbest
            copie_particule = particules[i].copy()
            swaps_pbest = calculer_vitesse(copie_particule.copy(), pbest[i], copie_particule.copy())
            swaps_gbest = calculer_vitesse(copie_particule.copy(), gbest, copie_particule.copy())
            
            # Combinaison des vitesses pondérées
            vitesse = []
            if random.random() < w:
                vitesse += swaps_pbest
            if random.random() < w:
                vitesse += swaps_gbest
            
            # Mise à jour de la position
            nouvelle_solution = appliquer_vitesse(particules[i].copy(), vitesse)
            
            # Évaluation
            nouvelle_distance = calculer_distance_totale(nouvelle_solution, matrice_distances)
            ancienne_distance = calculer_distance_totale(particules[i], matrice_distances)
            
            # Mise à jour si amélioration
            if nouvelle_distance < ancienne_distance:
                particules[i] = nouvelle_solution.copy()
            
            # Mise à jour du pbest
            if nouvelle_distance < pbest_distances[i]:
                pbest[i] = nouvelle_solution.copy()
                pbest_distances[i] = nouvelle_distance
                
                # Mise à jour du gbest
                if nouvelle_distance < gbest_distance:
                    gbest = nouvelle_solution.copy()
                    gbest_distance = nouvelle_distance
        
        historique.append(gbest_distance)
        if it % 50 == 0 or it == iterations - 1:
            print(f"Itération {it:4d} → Meilleure distance : {gbest_distance:.2f}")
    
    print("Optimisation terminée ✅")
    return gbest, gbest_distance, historique


# ======== MATRICE DE TEST ========
matrice_distances = [
    [0, 2, 2, 7, 15, 2, 5, 7, 6, 5],
    [2, 0, 10, 4, 7, 3, 7, 15, 8, 2],
    [2, 10, 0, 1, 4, 3, 3, 4, 2, 3],
    [7, 4, 1, 0, 2, 15, 7, 7, 5, 4],
    [7, 10, 4, 2, 0, 7, 3, 2, 2, 7],
    [2, 3, 3, 7, 7, 0, 1, 7, 2, 10],
    [5, 7, 3, 7, 3, 1, 0, 2, 1, 3],
    [7, 7, 4, 7, 2, 7, 2, 0, 1, 10],
    [6, 8, 2, 5, 2, 2, 1, 1, 0, 15],
    [5, 2, 3, 4, 7, 10, 3, 10, 15, 0]
]

# ======== EXÉCUTION ========
meilleure_solution, meilleure_distance, historique = PSO_TSP(
    matrice_distances,
    nb_particules=50,
    iterations=500,
    w=0.8,
    c1=1.5,
    c2=1.5
)

print("\n=== RÉSULTATS FINAUX ===")
print(f"Meilleure solution trouvée : {meilleure_solution}")
print(f"Distance minimale : {meilleure_distance:.2f}")
