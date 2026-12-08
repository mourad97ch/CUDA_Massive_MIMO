// V1 : fonctions de lancement des noyaux generiques. Toutes les matrices sont rangees ligne par ligne
// et tous les pointeurs designent la memoire du GPU.
#pragma once

// Ht (colonnes x lignes) = transposee de H (lignes x colonnes)
void lancerTransposee(const float* H, float* Ht, int lignes, int colonnes);

// C (M x N) = A (M x K) * B (K x N) : produit dense generique
void lancerProduit(const float* A, const float* B, float* C, int M, int K, int N);

// Dinv = inverse de la diagonale de A (matrice n x n complete) ; E = A - diag(A)
void lancerDecomposition(const float* A, float* Dinv, float* E, int n);

// C = A - B (matrices n x n)
void lancerSoustraction(const float* A, const float* B, float* C, int n);
