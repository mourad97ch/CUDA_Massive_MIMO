# V3

Responsable : Mohamed Aziz Amiri (M4, a confirmer)

## Taches (texte officiel de la matrice de tracabilite)

- [x] **V3.1** - Expose V2 intermediates, global traffic and kernel boundaries
  - Rapport : §6.1
  - Preuve : Report dataflow/traffic table
- [x] **V3.2** - Propose at least two fusion boundaries
  - Rapport : §6.2
  - Preuve : Report candidate table/diagram
- [x] **V3.3** - Analyze benefits/risks of each fusion candidate
  - Rapport : §6.2
  - Preuve : Report trade-off analysis
- [x] **V3.4** - Select, justify and implement one fused design
  - Rapport : §6.3
  - Preuve : Report justification; 02_CUDA/V3/src/*
- [x] **V3.5** - Validate V3 against MATLAB and V2
  - Rapport : §6.5
  - Preuve : 03_Validation/MATLAB_Comparison/v3_validation.csv
- [x] **V3.6** - Quantify kernel-count/intermediate-storage changes
  - Rapport : §6.4
  - Preuve : Report V2/V3 comparison table
- [x] **V3.7** - Measure/profile V3 and compare it with V2
  - Rapport : §6.6
  - Preuve : 04_Performance/CUDA_Events/v3_timing.csv; 04_Performance/Nsight_Compute/v3_ncu_summary.csv
- [x] **V3.8** - Interpret the result, including a negative optimization result
  - Rapport : §6.7
  - Preuve : Report analysis

## Flot de donnees et dimensions

L'inverse de la diagonale, T1, T2 et la soustraction de V2 forment un seul noyau. `d`, `T1` et `T2` ne sont plus
stockes : chaque fil lit `A(i,i)`, `A(j,j)` et `A(i,j)` et ecrit directement `Ainv2(i,j)`.

```text
CPU : H (256x32) --H2D (une fois)--> GPU

GPU : H --transposee--> Ht (32x256)
      Ht, H --produit generique--> A (32x32) = Ht*H
      A --noyau fusionne--> Ainv2 (32x32)
          Ainv2(i,i) = 1 / A(i,i)
          Ainv2(i,j) = -((1/A(i,i)) * A(i,j)) * (1/A(j,j))    pour i != j

GPU --D2H (validation)--> CPU : Ainv2
```

| Noyau | Sortie | Fils utiles | Travail par fil | Grille |
|---|---|---|---|---|
| transposee | Ht 32x256 | 8 192 | 1 copie | blocs 8x8, 32 x 4 |
| produit (A) | A 32x32 | 1 024 | 256 MAC | blocs 8x8, 4 x 4 |
| fusionne | Ainv2 32x32 | 1 024 | 2 divisions, 2 multiplications | blocs 8x8, 4 x 4 |

3 lancements de noyaux au lieu de 6 (V1 et V2). Les operations et leur ordre sont ceux de V2 : le resultat doit etre
identique a celui de V2.

## Compilation et execution

Comme pour V2 : « x64 Native Tools Command Prompt for VS 2019 », verifier `nvcc --version` (11.2) et `cl` (19.29).
Depuis `02_CUDA\V3` :

```text
nvcc -O2 -arch=sm_75 -lineinfo -std=c++14 src\main_v3.cpp src\v3_kernels.cu -o mp2_v3.exe
mkdir out
mp2_v3.exe ..\..\03_Validation\MATLAB_Comparison\reference out ..\..\05_Reproducibility\MP2_identity.txt out\v3_timing.csv 100
```

Validation, dans MATLAB depuis `03_Validation\MATLAB_Comparison` : `mp2_comparer('v3', '..\..\02_CUDA\V3\out')`.
V3 n'ecrit que `Ainv2.bin` : `T1` et `T2` n'existent plus et ne peuvent plus etre valides separement.

## Resultats et limites

Etat : V3 compilee et executee sur la RTX 2080 Ti ; validation MATLAB (PASS, identique a V2 octet pour octet),
memcheck (0 erreur), temps et profil Nsight Compute (`ainv2Fusionne`) faits. Conception, resultats et analyse :
`01_Report/rapport.md`, etape 10. Captures de preuve : `Preuves_Compilation/` et `04_Performance/Nsight_Compute/`.

Gain mesure sur la chaine de noyaux : environ x2 (50,3 -> 24,0 us), avec une seule serie de mesures. Il vient de la
suppression de 3 lancements, pas de la reduction du trafic memoire.

Code redige avec l'assistance de Claude (voir `docs/journal_assistance_IA.md`) : le responsable doit le relire, le
comprendre et le verifier.
