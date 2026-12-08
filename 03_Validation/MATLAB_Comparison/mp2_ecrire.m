function mp2_ecrire(fichier, M, type)
%MP2_ECRIRE  Ecrit une matrice reelle en binaire, ligne par ligne (ordre C).
f = fopen(fichier, 'w', 'ieee-le');
assert(f > 0, 'Impossible d''ecrire %s', fichier);
fermer = onCleanup(@() fclose(f));
fwrite(f, M.', type);
end
