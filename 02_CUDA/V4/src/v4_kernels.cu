// V4 : les noyaux de V3 sont inchanges ; seul le flux de lancement est ajoute.
// V3 : les quatre petits noyaux (inverse de la diagonale, T1, T2, soustraction) sont fusionnes en un seul. Chaque fil calcule un element de A^-1_(2) a partir de A seule :
//   d_i = 1 / A(i,i)         (calcule dans le fil, pas stocke)
//   hors diagonale : (d_i * A(i,j)) * d_j, change de signe      diagonale : d_i
// Les operations et leur ordre sont ceux de V2 (T1 = d_i * A, T2 = T1 * d_j, 0 - T2) : le resultat doit etre identique.
#include <cuda_runtime.h>
#include "v4_kernels.h"

namespace {

constexpr int COTE = 8;

dim3 grillePour(int colonnes, int lignes)
{
    return dim3((colonnes + COTE - 1) / COTE, (lignes + COTE - 1) / COTE);
}

__global__ void transposee(const float* H, float* Ht, int lignes, int colonnes)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;   // ligne de Ht : 0 .. colonnes-1
    const int j = blockIdx.x * blockDim.x + threadIdx.x;   // colonne de Ht : 0 .. lignes-1
    if (i >= colonnes || j >= lignes) return;
    Ht[i * lignes + j] = H[j * colonnes + i];
}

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

__global__ void ainv2Fusionne(const float* A, float* Ainv2, int n)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    const float di = 1.0f / A[i * n + i];
    if (i == j) {
        Ainv2[i * n + j] = di;
        return;
    }
    const float dj = 1.0f / A[j * n + j];
    const float t1 = di * A[i * n + j];      // T1(i,j)
    const float t2 = t1 * dj;                // T2(i,j)
    Ainv2[i * n + j] = -t2;                  // 0 - T2(i,j)
}

} // namespace

void lancerTransposee(const float* H, float* Ht, int lignes, int colonnes, cudaStream_t flux)
{
    transposee<<<grillePour(lignes, colonnes), dim3(COTE, COTE), 0, flux>>>(H, Ht, lignes, colonnes);
}

void lancerProduit(const float* A, const float* B, float* C, int M, int K, int N, cudaStream_t flux)
{
    produit<<<grillePour(N, M), dim3(COTE, COTE), 0, flux>>>(A, B, C, M, K, N);
}

void lancerAinv2Fusionne(const float* A, float* Ainv2, int n, cudaStream_t flux)
{
    ainv2Fusionne<<<grillePour(n, n), dim3(COTE, COTE), 0, flux>>>(A, Ainv2, n);
}
