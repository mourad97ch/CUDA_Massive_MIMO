function M = mp2_lire(fichier, lignes, colonnes, type)
%MP2_LIRE  Lit une matrice binaire ecrite ligne par ligne (ordre C) et verifie sa taille.
f = fopen(fichier, 'r', 'ieee-le');
assert(f > 0, 'Fichier introuvable : %s', fichier);
fermer = onCleanup(@() fclose(f));
v = fread(f, inf, [type '=>double']);
assert(numel(v) == lignes * colonnes, '%s : %d valeurs lues, %d attendues.', fichier, numel(v), lignes * colonnes);
M = reshape(v, colonnes, lignes).';
end
