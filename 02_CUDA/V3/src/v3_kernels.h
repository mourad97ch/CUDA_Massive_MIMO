// V3 : fusion. L'inverse de la diagonale, T1, T2 et la soustraction de V2 forment un seul noyau :
// A^-1_(2) se calcule directement a partir de A, sans d, T1 ni T2 en memoire globale.
// Toutes les matrices sont rangees ligne par ligne et tous les pointeurs designent la memoire du GPU.
#pragma once

// Ht (colonnes x lignes) = transposee de H (lignes x colonnes)
void lancerTransposee(const float* H, float* Ht, int lignes, int colonnes);

// C (M x N) = A (M x K) * B (K x N) : produit dense, utilise seulement pour A = Ht * H
void lancerProduit(const float* A, const float* B, float* C, int M, int K, int N);

// Ainv2(i, i) = 1 / A(i, i) ;  Ainv2(i, j) = -(A(i, j) / (A(i, i) A(j, j)))  pour i != j  (A n x n)
void lancerAinv2Fusionne(const float* A, float* Ainv2, int n);
