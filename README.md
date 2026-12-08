# GEI1084 - Mini-projet 2 : acceleration CUDA de la detection ZF basee sur NSE

## Etape actuelle : generer la reference MATLAB (H, A, D, E, T1, T2, Ainv2)

On avance petit a petit. Pour l'instant, le depot contient seulement ce qui est necessaire a cette etape.

### Ce qu'on calcule

Canal H (256 x 32), puis :

```text
A     = H' * H            matrice de Gram, 32 x 32
D     = diagonale de A
E     = A - D
Dinv  = inverse de D
T1    = Dinv * E
T2    = T1 * Dinv
Ainv2 = Dinv - T2         approximation de Neumann d'ordre 2 de inv(A)
```

### Fichiers

| Fichier | Role |
|---|---|
| `05_Reproducibility/MP2_identity.txt` | jeton et graine (jamais le code permanent) |
| `03_Validation/MATLAB_Comparison/mp2_reference.m` | script a lancer : cree la reference |
| `mp2_chemins.m` | lit le jeton, la graine et les dossiers |
| `mp2_realisation.m`, `mp2_qam4_mod.m` | canal, symboles 4-QAM, bruit |
| `mp2_matrices.m` | calcul de A, Dinv, E, T1, T2, Ainv2 |
| `mp2_ecrire.m` | ecrit une matrice en `.bin` |
| `mp2_metriques.m` | BER et EVM de reference |
| `mp2_graphiques.m` | figures : matrice A, convergence, NSE2 contre exacte, constellations, comparaison CUDA |
| `mp2_deriver_identite.m` | verifie le jeton et la graine a partir du code permanent (variable locale) |
| `03_Validation/System_Level/mp2_systeme.m` | validation systeme : BER, EVM et constellation avec l'`Ainv2` de CUDA (depuis `03_Validation/System_Level` : `mp2_systeme('v3', '../../02_CUDA/V3/out/Ainv2.bin')`) |

### Lancer

Dans MATLAB :

```matlab
cd 03_Validation/MATLAB_Comparison
mp2_reference
```

Cela cree le dossier `reference/` (H.bin, H_lot.bin, matrices de reference, reference_resume.txt).


