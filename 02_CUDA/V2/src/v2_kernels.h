// V2 : fonctions de lancement. Les produits par la matrice diagonale D^-1 sont remplaces par de simples mises a
// l'echelle ; D^-1 est stockee sous forme d'un vecteur d (n valeurs), pas d'une matrice n x n.
// Toutes les matrices sont rangees ligne par ligne et tous les pointeurs designent la memoire du GPU.
#pragma once

// Ht (colonnes x lignes) = transposee de H (lignes x colonnes)
void lancerTransposee(const float* H, float* Ht, int lignes, int colonnes);

// C (M x N) = A (M x K) * B (K x N) : produit dense, utilise seulement pour A = Ht * H
void lancerProduit(const float* A, const float* B, float* C, int M, int K, int N);

// d[i] = 1 / A(i, i)
void lancerInverseDiagonale(const float* A, float* d, int n);

// T1(i, j) = d[i] * A(i, j) pour i != j, 0 sur la diagonale   (T1 = D^-1 E)
void lancerEchelleT1(const float* A, const float* d, float* T1, int n);

// T2(i, j) = T1(i, j) * d[j]                                  (T2 = T1 D^-1)
void lancerEchelleT2(const float* T1, const float* d, float* T2, int n);

// Ainv2(i, j) = (i == j ? d[i] : 0) - T2(i, j)                (A^-1_(2) = D^-1 - T2)
void lancerSoustractionDiagonale(const float* d, const float* T2, float* Ainv2, int n);
