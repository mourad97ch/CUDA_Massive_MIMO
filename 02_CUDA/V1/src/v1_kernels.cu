// V1 : chaine generique A^-1_(2) = D^-1 - D^-1 E D^-1, residente sur le GPU.
// Volontairement non optimisee : les produits par D^-1 sont des produits denses (la structure diagonale
// sera exploitee en V2).
#include <cuda_runtime.h>
#include "v1_kernels.h"

namespace {

constexpr int COTE = 8;   // blocs de 8 x 8 fils, comme K1 au laboratoire 6

dim3 grillePour(int colonnes, int lignes)
{
    return dim3((colonnes + COTE - 1) / COTE, (lignes + COTE - 1) / COTE);
}

// Un fil par element de la sortie (colonnes x lignes).
__global__ void transposee(const float* H, float* Ht, int lignes, int colonnes)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;   // ligne de Ht : 0 .. colonnes-1
    const int j = blockIdx.x * blockDim.x + threadIdx.x;   // colonne de Ht : 0 .. lignes-1
    if (i >= colonnes || j >= lignes) return;
    Ht[i * lignes + j] = H[j * colonnes + i];
}

// Un fil par element C(i, j) : generalisation rectangulaire du noyau K1 du laboratoire 6.
__global__ void produit(const float* A, const float* B, float* C, int M, int K, int N)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M || j >= N) return;
    float somme = 0.0f;
    for (int k = 0; k < K; ++k) {
        somme += A[i * K + k] * B[k * N + j];
    }
    C[i * N + j] = somme;
}

__global__ void decomposition(const float* A, float* Dinv, float* E, int n)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    const bool diagonale = (i == j);
    Dinv[i * n + j] = diagonale ? 1.0f / A[i * n + i] : 0.0f;
    E[i * n + j] = diagonale ? 0.0f : A[i * n + j];
}

__global__ void soustraction(const float* A, const float* B, float* C, int n)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    C[i * n + j] = A[i * n + j] - B[i * n + j];
}

} // namespace

void lancerTransposee(const float* H, float* Ht, int lignes, int colonnes)
{
    transposee<<<grillePour(lignes, colonnes), dim3(COTE, COTE)>>>(H, Ht, lignes, colonnes);
}

void lancerProduit(const float* A, const float* B, float* C, int M, int K, int N)
{
    produit<<<grillePour(N, M), dim3(COTE, COTE)>>>(A, B, C, M, K, N);
}

void lancerDecomposition(const float* A, float* Dinv, float* E, int n)
{
    decomposition<<<grillePour(n, n), dim3(COTE, COTE)>>>(A, Dinv, E, n);
}

void lancerSoustraction(const float* A, const float* B, float* C, int n)
{
    soustraction<<<grillePour(n, n), dim3(COTE, COTE)>>>(A, B, C, n);
}
