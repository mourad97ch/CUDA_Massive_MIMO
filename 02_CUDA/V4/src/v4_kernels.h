// V4 : memes noyaux que V3 (transposee, produit, noyau fusionne), mais chaque lancement recoit un flux CUDA.
// Toutes les matrices sont rangees ligne par ligne et tous les pointeurs designent la memoire du GPU.
#pragma once
#include <cuda_runtime.h>

// Ht (colonnes x lignes) = transposee de H (lignes x colonnes)
void lancerTransposee(const float* H, float* Ht, int lignes, int colonnes, cudaStream_t flux);

// C (M x N) = A (M x K) * B (K x N) : utilise seulement pour A = Ht * H
void lancerProduit(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t flux);

// Ainv2(i, i) = 1 / A(i, i) ;  Ainv2(i, j) = -((1/A(i,i)) * A(i,j)) * (1/A(j,j))  pour i != j  (A n x n)
void lancerAinv2Fusionne(const float* A, float* Ainv2, int n, cudaStream_t flux);
