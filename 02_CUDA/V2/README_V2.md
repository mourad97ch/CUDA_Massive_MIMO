# V2

Responsable : Abdoulrazack Abib Ahmed (M3, a confirmer)

## Taches (texte officiel de la matrice de tracabilite)

- [x] **V2.1** - Derive the element-wise diagonal-scaling expressions
  - Rapport : §5.1
  - Preuve : Report derivation
- [x] **V2.2** - Quantify dense-GEMM versus diagonal-scaling work
  - Rapport : §5.4
  - Preuve : Report complexity table/calculation
- [x] **V2.3** - Propose at least two credible CUDA organizations
  - Rapport : §5.2
  - Preuve : Report alternatives table/diagram
- [x] **V2.4** - Select, justify and implement one V2 organization
  - Rapport : §5.3
  - Preuve : Report justification; 02_CUDA/V2/src/*
- [x] **V2.5** - Validate V2 against MATLAB and V1
  - Rapport : §5.5
  - Preuve : 03_Validation/MATLAB_Comparison/v2_validation.csv
- [x] **V2.6** - Measure/profile V2 and compare it with V1
  - Rapport : §5.6
  - Preuve : 04_Performance/CUDA_Events/v2_timing.csv; 04_Performance/Nsight_Compute/v2_ncu_summary.csv
- [x] **V2.7** - Explain theoretical work reduction versus measured speedup
  - Rapport : §5.7
  - Preuve : Report analysis
- [x] **V2.8** - Identify remaining traffic/boundaries that motivate V3
  - Rapport : §5.7
  - Preuve : Report transition analysis

## Flot de donnees et dimensions

D^-1 est diagonale : elle est stockee en vecteur `d` (32 valeurs) et les produits denses de V1 deviennent des mises
a l'echelle element par element. `E` n'est plus stockee : hors diagonale, `E(i,j) = A(i,j)`.

```text
CPU : H (256x32) --H2D (une fois)--> GPU

GPU : H --transposee--> Ht (32x256)
      Ht, H --produit generique--> A (32x32) = Ht*H
      A --inverse de la diagonale--> d (32)          d[i] = 1 / A(i,i)
      A, d --echelle--> T1 (32x32)                   T1(i,j) = d[i] * A(i,j), 0 sur la diagonale
      T1, d --echelle--> T2 (32x32)                  T2(i,j) = T1(i,j) * d[j]
      d, T2 --soustraction--> Ainv2 (32x32)          Ainv2(i,j) = (i==j ? d[i] : 0) - T2(i,j)

GPU --D2H (validation)--> CPU : T1, T2, Ainv2
```

| Noyau | Sortie | Fils utiles | Travail par fil | Grille |
|---|---|---|---|---|
| transposee | Ht 32x256 | 8 192 | 1 copie | blocs 8x8, 32 x 4 |
| produit (A) | A 32x32 | 1 024 | 256 MAC | blocs 8x8, 4 x 4 |
| inverse diagonale | d (32) | 32 | 1 division | 1 bloc de 32 fils |
| echelle T1 | T1 32x32 | 1 024 | 1 multiplication | blocs 8x8, 4 x 4 |
| echelle T2 | T2 32x32 | 1 024 | 1 multiplication | blocs 8x8, 4 x 4 |
| soustraction | Ainv2 32x32 | 1 024 | 1 soustraction | blocs 8x8, 4 x 4 |

Toujours 6 lancements de noyaux, comme en V1. Seul le produit pour A reste dense.

## Compilation et execution

Comme pour V1 : « x64 Native Tools Command Prompt for VS 2019 », verifier `nvcc --version` (11.2) et `cl` (19.29).
Depuis `02_CUDA\V2` :

```text
nvcc -arch=sm_75 -lineinfo src\main_v2.cpp src\v2_kernels.cu -o mp2_v2.exe
mkdir out
mp2_v2.exe ..\..\03_Validation\MATLAB_Comparison\reference out ..\..\05_Reproducibility\MP2_identity.txt out\v2_timing.csv 100
```

Validation, dans MATLAB depuis `03_Validation\MATLAB_Comparison` : `mp2_comparer('v2', '..\..\02_CUDA\V2\out')`.
V2 n'ecrit pas `Dinv.bin` (c'est un vecteur) : seule `Ainv2.bin` est comparee, comme le prevoit `mp2_comparer`.

## Resultats et limites

Etat : V2 compilee et executee sur la RTX 2080 Ti ; validation MATLAB (PASS, identique a V1 octet pour octet),
memcheck (0 erreur), temps et profil Nsight Compute (`echelleT1` contre le produit de T1 de V1) faits. Derivation,
choix d'organisation, resultats et analyse : `01_Report/rapport.md`, etape 9. Captures de preuve :
`Preuves_Compilation/` et `04_Performance/Nsight_Compute/`.

Le gain mesure sur la chaine est faible (environ 4 %, avec une seule serie de mesures) : le cout de lancement des
noyaux domine. C'est ce qui motive V3.

Code redige avec l'assistance de Claude (voir `docs/journal_assistance_IA.md`) : le responsable doit le relire, le
comprendre et le verifier.
