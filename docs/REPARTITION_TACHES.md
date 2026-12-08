# Repartition des taches - Mini-projet 2 (proposition pour 5 membres)

Les identifiants de taches sont ceux de `06_BCAPG/MP2_Task_Outcome_Traceability_Matrix.csv`.
Repartition proposee le 2026-12-05 d'apres les roles du mini-projet 1 ; **chaque membre doit la confirmer**.
Chaque membre reste responsable de **ce qu'il remet**, mais tous doivent pouvoir
l'expliquer : l'integration et le rapport reposent sur les interfaces entre les parties.

## M1 - Mourad Chrami : Reference, systeme et decision

| Taches | Rapport | Livrables |
|---|---|---|
| MODEL.1 formulation, derivation ZF et NSE2 | §1-§2 | equations et narration |
| INIT.1 reference figee, TOKEN/SEED, convention d'echange | §3 | `05_Reproducibility/`, `03_Validation/MATLAB_Comparison/` |
| SYS.1 BER, EVM et constellation avec les sorties CUDA | §8 | `03_Validation/System_Level/` |
| DEC.1 matrice de decision et recommandation (avec relecture de tous) | §10 | tableau de decision |
| INFO.1A-1E : tenir `learning_information_log.csv` a jour, assembler | §18 | `06_BCAPG/learning_information_log.csv` |
| TEAM.1 : assembler les paragraphes individuels | §12 | `06_BCAPG/contribution_matrix.csv` |

## M2 - Haroun Azzabi : V1, responsabilite et assemblage

| Taches | Rapport | Livrables |
|---|---|---|
| V1.1 a V1.8 : dimensions, flot, noyaux, validation, memcheck, temps, profil, diagnostic | §4 | `02_CUDA/V1/`, `v1_validation.csv`, `v1_timing.csv`, `v1_ncu_summary.csv`, `v1_memcheck.txt` |
| RESP.1A-1C : defaillances, plan d'assurance avant diffusion, limites connues | §14 | `engineering_responsibility_checklist.csv` |
| PERF.1 : tableaux de comparaison V1-V4 (donnees des autres) | §9 | tableaux du rapport |
| COMM.1 : README, organisation du depot, rapport final, ZIP, tag | §13 | `README.md`, `07_Repository/` |

La V1 a deja un squelette de code ecrit avec l'assistance de Claude : le responsable doit le compiler et le valider.

## M3 - Abdoulrazack Abib Ahmed : V2 et impacts

| Taches | Rapport | Livrables |
|---|---|---|
| V2.1 a V2.4 : derivation, travail dense contre diagonal, 2 organisations, choix | §5.1-§5.4 | `02_CUDA/V2/` |
| V2.5 a V2.8 : validation, mesures, gain theorique contre mesure, limites motivant V3 | §5.5-§5.7 | `v2_validation.csv`, `v2_timing.csv`, resume NCU |
| SUS.1A-1C : chaines d'impacts, mitigations, recommandation | §15 | `impact_mitigation_matrix.csv` |

## M4 - Mohamed Aziz Amiri : V3 et ethique

| Taches | Rapport | Livrables |
|---|---|---|
| V3.1 a V3.4 : flot V2, 2 frontieres de fusion, choix, implementation | §6.1-§6.3 | `02_CUDA/V3/` |
| V3.5 a V3.8 : validation, noyaux et stockage, mesures et profils, resultat | §6.4-§6.7 | `v3_validation.csv`, `v3_timing.csv`, resume NCU |
| ETH.1A-1C : provenance, declaration d'assistance IA, integrite des mesures | §16 | `provenance_and_assistance.csv` |

## M5 - Hatem Chaabane : V4 et economie

| Taches | Rapport | Livrables |
|---|---|---|
| V4.1 a V4.5 : sens de r, taille B, flux 1/2/4, dependances, implementation | §7.1-§7.4 | `02_CUDA/V4/` |
| V4.6 a V4.9 : validation de tous les cas, debit, analyse, recommandation | §7.5-§7.8 | `v4_batch_validation.csv`, `v4_throughput.csv` |
| ECO.1A-1C : scenario, cout de cycle de vie GPU/FPGA, sensibilite | §17 | `gpu_fpga_cost_benefit.csv` |

## Pour tous

| Tache | Qui | Detail |
|---|---|---|
| TEAM.1 | chaque membre | un paragraphe a la premiere personne : implementation, analyse, decisions, preuves, interfaces, integration |
| INFO.1A-1E | chaque membre | au moins une entree substantielle du journal (M3 : V2, M4 : V3, M5 : V4, M2 ou M1 : analyse large) |
| LIM.1 | chaque responsable de version | limites de sa version et amelioration suivante (§11) |
| Carte des preuves | chaque membre | completer les lignes de ses taches dans `grading_evidence_submission_map.csv` et la matrice de tracabilite |
| Journal IA | chaque membre | noter chaque usage de l'IA dans `docs/journal_assistance_IA.md` |

## Dependances

| Ce qui doit etre pret | Pour que |
|---|---|
| Reference MATLAB et format d'echange (M1) | M2 a M5 puissent valider |
| V1 valide (M2) | M3 compare V2 a V1 |
| V2 validee (M3) | M4 part du flot V2 |
| Protocole de mesure commun (M2) | toutes les versions soient comparables |
| Signatures de lancement communes (M2) | M5 reutilise les noyaux de V2 ou V3 |
| Toutes les versions mesurees | M2 (PERF.1), M1 (DEC.1) et tous (LIM.1) |

M5 peut concevoir les flux et la taille du lot pendant que M3 et M4 travaillent.

## Choix de l'attribution

Mourad Chrami (M1) : reference MATLAB, depot et coordination au mini-projet 1. Haroun Azzabi (M2) : verification
et diagnostic. Abdoulrazack Abib Ahmed (M3) : tache cadree par la derivation de l'enonce. Mohamed Aziz Amiri (M4) :
integration et rejeu automatise. Hatem Chaabane (M5) : scripts de mesure et ordonnancement. Les preferences des
membres priment sur cette deduction.

## Avec 4 membres

M5 disparait. M1 prend V4 et M2 prend ECO.1A-1C. Garder deux personnes differentes pour V2 et V3.

## Regles communes

- Mesurer seulement une version qui a passe la validation numerique.
- Conserver les journaux et CSV bruts, y compris les resultats negatifs.
- Ne jamais ecrire le code permanent.
