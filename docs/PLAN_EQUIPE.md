# Plan d'equipe - Mini-projet 2 (proposition a discuter)

Repartition proposee pour 5 membres. A ajuster selon la taille reelle de l'equipe.

## Repartition

| Role | Nom | Partie technique | Analyse du rapport | Livrables principaux |
|---|---|---|---|---|
| M1 | Mourad Chrami | MATLAB de reference, TOKEN/SEED, format d'echange, validation systeme (INIT.1, SYS.1) | section 18 (coordination du journal) | `05_Reproducibility/`, `03_Validation/System_Level/`, `learning_information_log.csv` |
| M2 | Haroun Azzabi | V1 : noyaux generiques, validation, mesures, profil | section 14 responsabilite | `02_CUDA/V1/`, `engineering_responsibility_checklist.csv` |
| M3 | Abdoulrazack Abib Ahmed | V2 : derivation, 2 organisations, implementation | section 15 impacts et mitigations | `02_CUDA/V2/`, `impact_mitigation_matrix.csv` |
| M4 | Mohamed Aziz Amiri | V3 : analyse du flot, 2 fusions candidates, implementation | section 16 ethique et provenance | `02_CUDA/V3/`, `provenance_and_assistance.csv` |
| M5 | Hatem Chaabane | V4 : lot, 1/2/4 streams, debit | section 17 couts GPU/FPGA | `02_CUDA/V4/`, `gpu_fpga_cost_benefit.csv` |

Avec 4 membres : confier V2 et V3 a des personnes differentes et partager la validation systeme avec le responsable
de V1. Redistribuer ensuite les analyses 14 a 18.

## En commun

- Sections 9 a 11 : comparaison V1-V4, matrice de decision, recommandation, limites.
- Section 12 : **chaque membre** ecrit son paragraphe a la premiere personne ; `contribution_matrix.csv` coherent.
- Section 18 : au moins une entree substantielle pour V2, V3, V4 et une pour une analyse large.

## Interfaces a figer avant de coder

| Interface | Decision | Responsable |
|---|---|---|
| Calcul de MP2_TOKEN et SEED (methode a confirmer avec le professeur) | | M1 |
| Format des fichiers MATLAB <-> CUDA, ordre colonne/ligne, type float ou double | | M1 |
| Signature commune des fonctions de lancement V1 a V4 | | M2 |
| Metriques d'erreur et tolerance justifiee | | M1 |
| Protocole de mesure (echauffement, repetitions, bornes) | | M2 |
| Taille B du lot V4 | | M5 |

## Jalons

| # | Jalon | Termine quand | Date |
|---|---|---|---|
| J0 | Reference figee | MATLAB execute, dimensions et BER/EVM notes, interfaces decidees | |
| J1 | V1 valide | erreurs intermediaires, memcheck, temps, profil | |
| J2 | V2 valide | equivalence MATLAB et V1, comparaison mesuree | |
| J3 | V3 valide | equivalence V2, noyaux et stockage compares | |
| J4 | V4 valide | tous les cas, debit pour 1, 2 et 4 streams | |
| J5 | Systeme et analyses | BER/EVM/constellation, sections 9 a 18 | |
| J6 | Remise | cartes de preuves completes, PDF, tag, ZIP verifie | |

La V4 peut commencer par la conception des streams avant la fin de V3.

## Travail avec Git (proposition)

- `main` : version stable ; une branche par tache (`v1`, `v2`, `v3`, `v4`, `validation`, `analyses`).
- Chaque fusion passe par une demande de tirage relue par un autre membre.
- Un tag unique au moment de la remise, cite dans `07_Repository/repository_information.txt`.

## Points a demander au professeur

- Confirmer la regle retenue pour `MP2_TOKEN` et `SEED` (voir `05_Reproducibility/run_instructions.txt`).
- Date et plateforme de remise, taille de l'equipe.
- Portee permise de l'assistance IA.

## A savoir sur le MATLAB fourni

- `receivedSignalK_NSE` utilise `Ainv = inv(A)` (inverse exacte). La reference NSE2 doit utiliser `Ainv2`.
- `M = 4` correspond au 4-QAM, malgre le commentaire qui mentionne le 16-QAM.
