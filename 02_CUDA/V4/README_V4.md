# V4

Responsable : Hatem Chaabane (M5, a confirmer)

## Taches (texte officiel de la matrice de tracabilite)

- [ ] **V4.1** - Define r physically/computationally and explain job independence
  - Rapport : §7.1
  - Preuve : Report definition/dataflow
- [ ] **V4.2** - Choose and justify a deterministic batch B
  - Rapport : §7.2
  - Preuve : Report; 05_Reproducibility/MP2_identity.txt or batch config
- [ ] **V4.3** - Design 1-, 2- and 4-stream schedules for the same batch
  - Rapport : §7.3
  - Preuve : Report schedule diagrams; 02_CUDA/V4/README_V4.md
- [ ] **V4.4** - Identify ordering, event and synchronization requirements
  - Rapport : §7.4
  - Preuve : Report dependency diagram; source excerpts
- [ ] **V4.5** - Implement the 1/2/4-stream versions without changing the algorithm
  - Rapport : §7.3-§7.4
  - Preuve : 02_CUDA/V4/src/*
- [ ] **V4.6** - Validate every batch job for every required configuration
  - Rapport : §7.5
  - Preuve : 03_Validation/MATLAB_Comparison/v4_batch_validation.csv
- [ ] **V4.7** - Measure batch time and calculate throughput for 1/2/4 streams
  - Rapport : §7.6-§7.7
  - Preuve : 04_Performance/V4_Throughput/v4_1stream.csv; v4_2stream.csv; v4_4stream.csv; v4_throughput_summary.csv
- [ ] **V4.8** - Analyze scaling/saturation without claiming unproven overlap
  - Rapport : §7.8
  - Preuve : Report analysis
- [ ] **V4.9** - Recommend a stream configuration and state when it could change
  - Rapport : §7.8
  - Preuve : Report recommendation

## Flot de donnees et dimensions

Un travail r = un canal H_r (256x32) du lot `H_lot.bin` (B = 16 canaux, provisoire). Les canaux sont independants :
chacun a ses propres tampons GPU (H, Ht, A, Ainv2) et son propre bloc de sortie. Aucun noyau ne lit ce qu'un autre
canal ecrit.

```text
canal r (flux r % S) :  H2D(H_r) -> transposee -> produit (A = Ht*H) -> noyau fusionne -> D2H(Ainv2_r)
```

Les noyaux sont ceux de V3, sans changement ; seul le flux de lancement est ajoute. Les 4 etapes d'un canal sont
sur le meme flux (ordre garanti). S = 1, 2 ou 4 flux : le canal r va sur le flux r % S. Memoire hote epinglee
(`cudaMallocHost`) pour que les copies asynchrones puissent se recouvrir avec les noyaux.

Mesure : evenements CUDA sur le flux 0 autour du lot complet (H2D + noyaux + D2H), 100 repetitions, un lot
d'echauffement. Debit = B / temps moyen du lot.

## Compilation et execution

Depuis `02_CUDA\V4`, dans « x64 Native Tools Command Prompt for VS 2019 » :

```text
nvcc -O2 -arch=sm_75 -lineinfo -std=c++14 src\main_v4.cpp src\v4_kernels.cu -o mp2_v4.exe
mkdir out\streams_1 out\streams_2 out\streams_4
mp2_v4.exe ..\..\03_Validation\MATLAB_Comparison\reference out ..\..\05_Reproducibility\MP2_identity.txt ..\..\04_Performance\V4_Throughput 100
```

Validation, dans MATLAB depuis `03_Validation\MATLAB_Comparison` (une fois par configuration) :
`mp2_comparer('v4', '..\..\02_CUDA\V4\out\streams_1', [], 1)`, puis `streams_2` avec 2 et `streams_4` avec 4.

## Resultats et limites

Etat : code ecrit, pas encore compile ni execute.
