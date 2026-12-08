function mp2_graphiques(dossierCUDA, sauver)
%MP2_GRAPHIQUES  Figures de la reference MATLAB et, si on le demande, de la comparaison avec CUDA.
%   mp2_graphiques                            figures 1 a 5 : donnees et reference
%   mp2_graphiques('..\..\02_CUDA\V1\out')    ajoute les figures 6 et 7 : comparaison avec les sorties CUDA
%
%   Les images sont enregistrees dans le dossier figures\ (pour le rapport).
%   mp2_graphiques(dossier, true)             enregistre aussi les images dans figures\ (plus lent)
if nargin < 1, dossierCUDA = ''; end
if nargin < 2, sauver = false; end

c = mp2_chemins();
dossierFig = '';                       % vide : on n'enregistre pas
if sauver
    dossierFig = fullfile(c.comparaison, 'figures');
    if ~exist(dossierFig, 'dir'), mkdir(dossierFig); end
end

% Memes donnees que mp2_reference (meme graine)
R = mp2_realisation(c.seed);
M = mp2_matrices(R.H);
AinvExacte = inv(M.A);
Z = R.H.' * R.Y;
Xnse = M.Ainv2 * Z;          % detection NSE2
Xzf = AinvExacte * Z;        % detection ZF exact

%% Figure 1 : matrice de Gram A (la diagonale domine)
fig = figure('Name', 'Matrice A');
imagesc(M.A); axis square; colorbar;
title('A = H^T H  (32 x 32)');
xlabel('colonne'); ylabel('ligne');
enregistrer(fig, dossierFig, '01_matrice_A.png');

%% Figure 2 : valeurs propres de D^-1 E (la serie converge si elles restent dans ]-1 ; 1[)
valeurs = sort(real(eig(M.T1)));
fig = figure('Name', 'Convergence de Neumann');
plot(valeurs, 'o-'); hold on;
yline(1, 'r--'); yline(-1, 'r--');
title(sprintf('Valeurs propres de D^{-1}E  (rayon spectral = %.4f)', M.rayon));
xlabel('indice'); ylabel('valeur propre');
enregistrer(fig, dossierFig, '02_valeurs_propres.png');

%% Figure 3 : inverse exacte, NSE2 et difference
fig = figure('Name', 'Inverse de A', 'Position', [100 100 1200 380]);
subplot(1, 3, 1); imagesc(AinvExacte); axis square; colorbar; title('inv(A) exacte');
subplot(1, 3, 2); imagesc(M.Ainv2); axis square; colorbar; title('A^{-1}_{(2)}  (NSE2)');
subplot(1, 3, 3); imagesc(abs(M.Ainv2 - AinvExacte)); axis square; colorbar; title('|NSE2 - exacte|');
enregistrer(fig, dossierFig, '03_inverse_exacte_et_NSE2.png');

%% Figure 4 : constellations (100 premiers vecteurs, soit 3200 symboles)
n = 1:30;
ideaux = [-1-1i, -1+1i, 1-1i, 1+1i];
fig = figure('Name', 'Constellations', 'Position', [100 100 1000 450]);
subplot(1, 2, 1);
pts = Xzf(:, n); plot(real(pts(:)), imag(pts(:)), '.', 'MarkerSize', 4); hold on;
plot(real(ideaux), imag(ideaux), 'k+', 'MarkerSize', 12, 'LineWidth', 2);
axis equal; grid on; xlim([-2.5 2.5]); ylim([-2.5 2.5]);
title('ZF exact'); xlabel('partie reelle'); ylabel('partie imaginaire');
subplot(1, 2, 2);
pts = Xnse(:, n); plot(real(pts(:)), imag(pts(:)), '.', 'MarkerSize', 4); hold on;
plot(real(ideaux), imag(ideaux), 'k+', 'MarkerSize', 12, 'LineWidth', 2);
axis equal; grid on; xlim([-2.5 2.5]); ylim([-2.5 2.5]);
title('NSE2'); xlabel('partie reelle'); ylabel('partie imaginaire');
enregistrer(fig, dossierFig, '04_constellations.png');

%% Figure 5 : distance de chaque symbole estime au symbole transmis
fig = figure('Name', 'Erreurs de symbole');
histogram(abs(Xzf(:) - R.X(:)), 60, 'Normalization', 'probability'); hold on;
histogram(abs(Xnse(:) - R.X(:)), 60, 'Normalization', 'probability');
legend('ZF exact', 'NSE2');
title('|x estime - x transmis|  (une erreur de decision apparait au-dessus de 1)');
xlabel('distance'); ylabel('proportion des symboles');
enregistrer(fig, dossierFig, '05_erreurs_de_symbole.png');

%% Comparaison avec CUDA (figures 6 et 7)
if isempty(dossierCUDA), return; end

noms = {'Dinv', 'T1', 'T2', 'Ainv2'};
K = 32;
erreurRelative = zeros(1, numel(noms));
fig = figure('Name', 'CUDA contre MATLAB', 'Position', [100 100 1200 800]);
for j = 1:numel(noms)
    ref = mp2_lire(fullfile(c.reference, [noms{j} '_ref.bin']), K, K, 'float64');
    cuda = mp2_lire(fullfile(dossierCUDA, [noms{j} '.bin']), K, K, 'float32');
    erreurRelative(j) = norm(cuda - ref, 'fro') / norm(ref, 'fro');
    subplot(2, 2, j);
    imagesc(abs(cuda - ref)); axis square; colorbar;
    title(sprintf('|CUDA - MATLAB| : %s', noms{j}));
    if strcmp(noms{j}, 'Ainv2'), AinvCuda = cuda; end
end
enregistrer(fig, dossierFig, '06_erreurs_CUDA_matrices.png');

fig = figure('Name', 'Erreur relative CUDA');
bar(erreurRelative); set(gca, 'YScale', 'log', 'XTickLabel', noms); hold on;
yline(1e-5, 'r--', 'seuil 1e-5');
title('Erreur relative de Frobenius : CUDA contre MATLAB');
ylabel('erreur relative');
enregistrer(fig, dossierFig, '07_erreur_relative_CUDA.png');

% Detection avec la matrice calculee par CUDA
Xcuda = AinvCuda * Z;
mCuda = mp2_metriques(R, Xcuda);
mNse = mp2_metriques(R, Xnse);
fprintf('NSE2 MATLAB : %d erreurs de bits, EVM_RMS = %.4f %%\n', mNse.erreurs, mNse.evmRMS);
fprintf('NSE2 CUDA   : %d erreurs de bits, EVM_RMS = %.4f %%\n', mCuda.erreurs, mCuda.evmRMS);
end

function enregistrer(fig, dossier, nom)
if isempty(dossier), return; end
exportgraphics(fig, fullfile(dossier, nom), 'Resolution', 150);
end
