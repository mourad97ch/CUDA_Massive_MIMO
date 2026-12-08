"""Analyse de la trace Nsight Systems de V4 exportee en texte (v4_streams.txt).

Pour chaque configuration (1, 2, 4 flux) et chaque lot de 16 canaux (80 operations GPU : 16 x (copie H, 3 noyaux, copie
du resultat)), calcule : etendue du lot sur le GPU, temps GPU occupe (somme des durees), recouvrements entre flux
differents, duree d'emission des appels CUDA cote CPU. Ecrit v4_nsys_analysis.csv. Usage : python analyse_nsys.py
Hypothese : les flux 13 / 14-15 / 16-19 correspondent a 1 / 2 / 4 flux (vu dans la chronologie) ; chaque configuration
contient 3 lots (echauffement + 2 mesures) de 80 operations, ranges par heure de debut.
"""
import csv
import re

GROUPES = {1: {13}, 2: {14, 15}, 4: {16, 17, 18, 19}}
OPERATIONS_PAR_LOT = 80

texte = open('v4_streams.txt', encoding='utf-8', errors='replace').read()


def champ(bloc, nom):
    return int(re.search(nom + r': (\d+)', bloc).group(1))


appels = {}   # correlationId -> (debut, fin) de l'appel CUDA cote CPU
for bloc in re.findall(r'TraceProcessEvent_ \{(.*?)\n\}\n', texte, re.S):
    appels[champ(bloc, 'correlationId')] = (champ(bloc, 'startNs'), champ(bloc, 'endNs'))

operations = []   # (debut, fin, flux, type, correlationId)
for bloc in re.findall(r'CudaEvent_ \{(.*?)\n\}\n', texte, re.S):
    if '  kernel {' in bloc:
        genre = 'K'
    elif '  memcpy {' in bloc:
        genre = 'H2D' if champ(bloc, 'copyKind') == 1 else 'D2H'
    else:
        continue
    operations.append((champ(bloc, 'startNs'), champ(bloc, 'endNs'), champ(bloc, 'streamId'), genre,
                       champ(bloc, 'correlationId')))

lignes = []
for nbFlux, flux in GROUPES.items():
    triees = sorted(o for o in operations if o[2] in flux)
    for lot in range(len(triees) // OPERATIONS_PAR_LOT):
        p = triees[lot * OPERATIONS_PAR_LOT:(lot + 1) * OPERATIONS_PAR_LOT]
        etendue = max(o[1] for o in p) - min(o[0] for o in p)
        occupe = sum(o[1] - o[0] for o in p)
        recouvrements = sum(1 for i in range(len(p)) for j in range(i + 1, len(p))
                            if p[i][2] != p[j][2] and min(p[i][1], p[j][1]) > max(p[i][0], p[j][0]))
        cpu = [appels[o[4]] for o in p if o[4] in appels]
        emission = max(c[1] for c in cpu) - min(c[0] for c in cpu)
        duree_appel = sum(c[1] - c[0] for c in cpu) / len(cpu)
        lignes.append([nbFlux, lot, 'echauffement' if lot == 0 else 'mesure', len(p), round(etendue / 1e3, 1),
                       round(occupe / 1e3, 1), round(100.0 * occupe / etendue, 1), recouvrements,
                       round(emission / 1e3, 1), round(duree_appel / 1e3, 1)])

with open('v4_nsys_analysis.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['streams', 'lot', 'role', 'operations_gpu', 'etendue_gpu_us', 'gpu_occupe_us', 'gpu_occupe_pct',
                'paires_recouvertes_flux_differents', 'emission_cpu_us', 'duree_moyenne_appel_us'])
    w.writerows(lignes)
for l in lignes:
    print(*l, sep=',')
