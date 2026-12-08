function mp2_comparaison_versions(sauver)
%MP2_COMPARAISON_VERSIONS  Compare les temps de V1, V2 et V3 (fichiers 02_CUDA\Vx\out\vx_timing.csv).
%   mp2_comparaison_versions          affiche le graphique
%   mp2_comparaison_versions(true)    l'enregistre aussi dans figures\
if nargin < 1, sauver = false; end

c = mp2_chemins();
versions = {'V1', 'V2', 'V3'};
chaine = zeros(1, 3);   % temps des noyaux (microsecondes)
total = zeros(1, 3);    % bout en bout : transfert de H + noyaux + retour du resultat

for k = 1:3
    T = readtable(fullfile(c.racine, '02_CUDA', versions{k}, 'out', [lower(versions{k}) '_timing.csv']));
    chaine(k) = 1000 * T.time_ms_mean(strcmp(T.stage, 'chaine_noyaux'));
    total(k) = 1000 * T.time_ms_mean(strcmp(T.stage, 'bout_en_bout_H2D_noyaux_D2H'));
end

fig = figure('Name', 'Comparaison V1 V2 V3', 'Position', [100 100 800 450]);
bar([chaine; total - chaine].', 'stacked');
set(gca, 'XTickLabel', {'V1 (6 noyaux)', 'V2 (6 noyaux)', 'V3 (3 noyaux)'});
legend('noyaux', 'transferts CPU/GPU', 'Location', 'northwest');
ylabel('temps moyen (\mus)');
title('Temps par version (100 repetitions, une seule serie)');
for k = 1:3
    text(k, total(k) + 2, sprintf('%.1f \\mus', total(k)), 'HorizontalAlignment', 'center');
    text(k, chaine(k) / 2, sprintf('%.1f', chaine(k)), 'HorizontalAlignment', 'center', 'Color', 'w');
end
ylim([0 max(total) * 1.15]);

fprintf('Chaine de noyaux : V1 %.1f, V2 %.1f, V3 %.1f us  (V3 contre V2 : x%.2f)\n', chaine, chaine(2) / chaine(3));
fprintf('Bout en bout     : V1 %.1f, V2 %.1f, V3 %.1f us  (V3 contre V2 : x%.2f)\n', total, total(2) / total(3));

if sauver
    dossier = fullfile(c.comparaison, 'figures');
    if ~exist(dossier, 'dir'), mkdir(dossier); end
    exportgraphics(fig, fullfile(dossier, '08_comparaison_versions.png'), 'Resolution', 150);
end
end
