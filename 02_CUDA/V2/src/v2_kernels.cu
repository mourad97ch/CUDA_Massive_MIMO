// V2 : meme chaine que V1, mais D^-1 est diagonale. Les produits denses D^-1 * E et T1 * D^-1
// (32 multiplications par element dont une seule utile) deviennent une multiplication par element.
//   T1(i, j) = d[i] * E(i, j)        et   E(i, j) = A(i, j) hors diagonale, 0 sur la diagonale
//   T2(i, j) = T1(i, j) * d[j]
// Organisation retenue : un fil par element de la sortie, blocs de 8 x 8 comme en V1.
#include <cuda_runtime.h>
#include "v2_kernels.h"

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

// Un fil par element de la diagonale.
__global__ void inverseDiagonale(const float* A, float* d, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    d[i] = 1.0f / A[i * n + i];
}

__global__ void echelleT1(const float* A, const float* d, float* T1, int n)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    T1[i * n + j] = (i == j) ? 0.0f : d[i] * A[i * n + j];
}

__global__ void echelleT2(const float* T1, const float* d, float* T2, int n)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    T2[i * n + j] = T1[i * n + j] * d[j];
}

__global__ void soustractionDiagonale(const float* d, const float* T2, float* Ainv2, int n)
{
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    Ainv2[i * n + j] = ((i == j) ? d[i] : 0.0f) - T2[i * n + j];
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

void lancerInverseDiagonale(const float* A, float* d, int n)
{
    inverseDiagonale<<<(n + 31) / 32, 32>>>(A, d, n);
}

void lancerEchelleT1(const float* A, const float* d, float* T1, int n)
{
    echelleT1<<<grillePour(n, n), dim3(COTE, COTE)>>>(A, d, T1, n);
}

void lancerEchelleT2(const float* T1, const float* d, float* T2, int n)
{
    echelleT2<<<grillePour(n, n), dim3(COTE, COTE)>>>(T1, d, T2, n);
}

void lancerSoustractionDiagonale(const float* d, const float* T2, float* Ainv2, int n)
{
    soustractionDiagonale<<<grillePour(n, n), dim3(COTE, COTE)>>>(d, T2, Ainv2, n);
}
