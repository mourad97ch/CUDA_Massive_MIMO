# V1

Responsable : Haroun Azzabi (M2, a confirmer)

## Taches (texte officiel de la matrice de tracabilite)

- [x] **V1.1** - State and verify all V1 matrix dimensions
  - Rapport : §4.1
  - Preuve : Report equations/dimension table
- [x] **V1.2** - Design and draw the generic device-resident multi-kernel dataflow
  - Rapport : §4.2
  - Preuve : Report dataflow figure; 02_CUDA/V1/README_V1.md
- [x] **V1.3** - Implement generic products and preserve device residency
  - Rapport : §4.2
  - Preuve : 02_CUDA/V1/src/*
- [x] **V1.4** - Validate D^-1, T1, T2 and A^-1_(2) against MATLAB
  - Rapport : §4.3
  - Preuve : 03_Validation/MATLAB_Comparison/v1_validation.csv
- [x] **V1.5** - Run memcheck and interpret what a clean result establishes
  - Rapport : §4.4
  - Preuve : 03_Validation/Sanitizer/v1_memcheck.txt
- [x] **V1.6** - Measure stage and end-to-end V1 timing
  - Rapport : §4.5
  - Preuve : 04_Performance/CUDA_Events/v1_timing.csv
- [x] **V1.7** - Profile one representative generic kernel
  - Rapport : §4.5
  - Preuve : 04_Performance/Nsight_Compute/v1_ncu_summary.csv; native report if available
- [x] **V1.8** - Diagnose dominant cost and structural weakness motivating V2
  - Rapport : §4.6
  - Preuve : Report analysis

## Flot de donnees et dimensions

```text
CPU : H (256x32) --H2D (une fois)--> GPU

GPU : H --transposee--> Ht (32x256)
      Ht, H --produit generique--> A (32x32) = Ht*H
      A --decomposition--> Dinv (32x32), E (32x32)
      Dinv, E --produit generique--> T1 (32x32) = Dinv*E
      T1, Dinv --produit generique--> T2 (32x32) = T1*Dinv
      Dinv, T2 --soustraction--> Ainv2 (32x32) = Dinv - T2

GPU --D2H (validation)--> CPU : Dinv, T1, T2, Ainv2
```

| Noyau | Sortie | Fils utiles | Travail par fil | Grille (blocs 8x8) |
|---|---|---|---|---|
| transposee | Ht 32x256 | 8 192 | 1 copie | 32 x 4 |
| produit (A) | A 32x32 | 1 024 | 256 MAC | 4 x 4 |
| decomposition | Dinv, E | 1 024 | 2 ecritures | 4 x 4 |
| produit (T1) | T1 32x32 | 1 024 | 32 MAC | 4 x 4 |
| produit (T2) | T2 32x32 | 1 024 | 32 MAC | 4 x 4 |
| soustraction | Ainv2 32x32 | 1 024 | 1 soustraction | 4 x 4 |

Octets : H 32 768 ; Ht 32 768 ; chaque matrice 32x32 : 4 096. Toutes les matrices sont en `float`, ligne par ligne.
A, Ht, Dinv, E, T1 et T2 restent sur le GPU entre les noyaux.

## Compilation et execution

Comme dans le tutoriel CUDA du cours : ouvrir « x64 Native Tools Command Prompt for VS 2019 » (pas VS 2022), puis
verifier `nvcc --version` (CUDA 11.2) et `cl` (MSVC 19.29). Depuis `02_CUDA\V1` :

```text
nvcc -arch=sm_75 src\main_v1.cpp src\v1_kernels.cu -o mp2_v1.exe
mkdir out
mp2_v1.exe ..\..\03_Validation\MATLAB_Comparison\reference out ..\..\05_Reproducibility\MP2_identity.txt out\v1_timing.csv 100
```

Arguments : dossier de reference, dossier de sortie, `MP2_identity.txt`, fichier des temps, nombre de repetitions.

Facultatif : si la variable `GEI1084_PC8` est definie dans le terminal (jamais dans un fichier), le programme verifie que l'identite derivee par `02_CUDA/common/mp2_identity.h` egale celle de `MP2_identity.txt`.

Le programme ecrit les matrices dans `out\`. La validation se fait ensuite dans MATLAB, depuis
`03_Validation\MATLAB_Comparison` : `mp2_comparer('v1', '..\..\02_CUDA\V1\out')`.

Memcheck (V1.5) et profil Nsight Compute (V1.7) : etapes suivantes, apres une premiere execution reussie.

## Resultats et limites

Etat : V1 compilee et executee sur la RTX 2080 Ti ; validation MATLAB (4 PASS), memcheck (0 erreur), temps et profil Nsight
Compute faits. Resultats et analyse : `01_Report/rapport.md`, etape 8. Les captures de preuve sont dans `Preuves_Compilation/`.

Code redige avec l'assistance de Claude (voir `docs/journal_assistance_IA.md`) : le responsable doit le relire, le
comprendre et le verifier.
