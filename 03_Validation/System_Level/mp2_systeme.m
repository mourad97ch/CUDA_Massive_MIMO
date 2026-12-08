function mp2_systeme(version, fichierAinv2)
%MP2_SYSTEME  Validation systeme (tache SYS.1) : BER, EVM et constellation.
%   mp2_systeme('v1', 'chemin/Ainv2.bin')
%   Reinjecte la matrice Ainv2 calculee par CUDA dans la meme realisation MATLAB
%   et la compare a NSE2 (MATLAB) et au ZF exact.
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))), 'MATLAB_Comparison'));
c = mp2_chemins();
if ~exist(c.systeme, 'dir'), mkdir(c.systeme); end

%% 1. Meme realisation que la reference (canal, symboles, bruit)
R = mp2_realisation(c.seed);
H = mp2_lire(fullfile(c.reference, 'H.bin'), R.N, R.K, 'float32');
assert(isequal(H, R.H), 'La realisation regeneree differe de la reference figee.');

%% 2. Trois detecteurs : ZF exact, NSE2 MATLAB, NSE2 CUDA
M = mp2_matrices(R.H);
AinvCUDA = mp2_lire(fichierAinv2, R.K, R.K, 'float32');
Z = R.H.' * R.Y;
noms = {'ZF_exact', 'NSE2_MATLAB', ['NSE2_CUDA_' lower(version)]};
sorties = {inv(M.A) * Z, M.Ainv2 * Z, AinvCUDA * Z};

%% 3. Tableau BER / EVM
fichier = fullfile(c.systeme, [lower(version) '_systeme.csv']);
f = fopen(fichier, 'w');
fprintf(f, 'MP2_TOKEN,SEED,detector,bit_errors,BER,EVM_rms_percent,EVM_max_percent\n');
for i = 1:3
    m = mp2_metriques(R, sorties{i});
    fprintf(f, '%s,%d,%s,%d,%.9g,%.9g,%.9g\n', c.jeton, c.seed, noms{i}, m.erreurs, m.ber, m.evmRMS, m.evmMax);
end
fclose(f);
type(fichier);

%% 4. Constellations (20 000 premiers points)
figure('Visible', 'off', 'Position', [100 100 1200 400]);
ideal = [-1+1i, -1-1i, 1+1i, 1-1i];
for i = 1:3
    subplot(1, 3, i);
    p = sorties{i}(1:20000);
    plot(real(p), imag(p), '.', 'MarkerSize', 3);
    hold on;
    plot(real(ideal), imag(ideal), 'k+', 'MarkerSize', 12, 'LineWidth', 2);
    axis equal;  grid on;
    title(strrep(noms{i}, '_', ' '));  xlabel('I');  ylabel('Q');
end
exportgraphics(gcf, fullfile(c.systeme, [lower(version) '_constellation.png']), 'Resolution', 200);
close(gcf);
end
