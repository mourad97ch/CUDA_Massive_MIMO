# Format d'echange MATLAB <-> CUDA (proposition M1, a approuver par l'equipe)

## Conventions

- Fichiers binaires bruts, sans en-tete, little-endian.
- Matrices ecrites **ligne par ligne** (ordre C) : l'element (i, j) est a l'indice `i * colonnes + j`.
- Entrees et sorties CUDA en `float` (4 octets) ; references MATLAB en `double` (8 octets).
- H est representable exactement en `float` : CUDA et MATLAB partent des memes valeurs.

## Fichiers produits par MATLAB (`reference/`)

| Fichier | Taille | Type | Role |
|---|---|---|---|
| `H.bin` | 256 x 32 | float | entree CUDA |
| `H_lot.bin` | B blocs de 256 x 32 | float | entree V4 |
| `A_ref.bin`, `Dinv_ref.bin`, `T1_ref.bin`, `T2_ref.bin`, `Ainv2_ref.bin` | 32 x 32 | double | references |
| `Ainv2_lot_ref.bin` | B blocs de 32 x 32 | double | reference V4 |
| `reference_resume.txt` | texte | | dimensions, BER, EVM |

## Fichiers attendus de CUDA

| Version | Fichiers (float, ligne par ligne) |
|---|---|
| V1 | `Dinv.bin`, `T1.bin`, `T2.bin`, `Ainv2.bin` (32 x 32 chacun) |
| V2, V3 | `Ainv2.bin` |
| V4 | `Ainv2_lot.bin` : B blocs de 32 x 32, dans l'ordre r = 1..B, pour chaque configuration de streams |

`Dinv` est la matrice 32 x 32 complete (zeros hors diagonale). `T1 = Dinv * E`, `T2 = T1 * Dinv`,
`Ainv2 = Dinv - T2`. CUDA calcule `A = H^T H` a partir de H.

## Utilisation dans MATLAB

```matlab
cd 03_Validation/MATLAB_Comparison
mp2_reference                          % reference figee (B = 16 provisoire)
mp2_comparer('v1', 'dossier_sorties_cuda')
mp2_comparer('v4', 'dossier_sorties_cuda', 1e-5, 2)
addpath('../System_Level')
mp2_systeme('v1', 'dossier_sorties_cuda/Ainv2.bin')
```

Le jeton et la graine sont lus dans `05_Reproducibility/MP2_identity.txt` ; le script s'arrete s'ils manquent.

## Les fichiers MATLAB

| Fichier | Role |
|---|---|
| `mp2_reference.m` | cree la reference et les fichiers pour CUDA |
| `mp2_realisation.m` | donnees figees : canal, symboles, bruit |
| `mp2_matrices.m` | les matrices A, Dinv, E, T1, T2 et Ainv2 |
| `mp2_comparer.m` | compare CUDA a la reference |
| `../System_Level/mp2_systeme.m` | BER, EVM et constellation |
| `mp2_chemins`, `mp2_lire`, `mp2_ecrire`, `mp2_metriques`, `mp2_qam4_mod` | petits outils |

## Provenance

Scripts adaptes de `uplink_massive_MIMO_detection.m` (enseignant), rediges avec l'assistance de Claude.
A declarer dans `06_BCAPG/provenance_and_assistance.csv` et a verifier par l'equipe.
