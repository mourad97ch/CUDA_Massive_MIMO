function mp2_reference(B)
%MP2_REFERENCE  Cree la reference MATLAB figee et les fichiers lus par CUDA.
%   mp2_reference       lot V4 de B = 16 canaux (valeur provisoire)
%   mp2_reference(B)    lot V4 de B canaux
%
%   Resultat : dossier reference\ avec H.bin, H_lot.bin et les matrices de reference.
%   Format : binaire, ligne par ligne (voir FORMAT_ECHANGE.md).
if nargin < 1, B = 16; end

c = mp2_chemins();
if ~exist(c.reference, 'dir'), mkdir(c.reference); end
fichier = @(nom) fullfile(c.reference, nom);

%% 1. Realisation figee : canal H, symboles, bruit
R = mp2_realisation(c.seed);

%% 2. Matrices de reference (double precision)
M = mp2_matrices(R.H);
assert(M.rayon < 1, 'La serie de Neumann ne converge pas (rayon %.3f).', M.rayon);

%% 3. Fichiers pour CUDA : entree en float32, references en float64
mp2_ecrire(fichier('H.bin'), R.H, 'float32');
mp2_ecrire(fichier('A_ref.bin'), M.A, 'float64');
mp2_ecrire(fichier('Dinv_ref.bin'), M.Dinv, 'float64');
mp2_ecrire(fichier('T1_ref.bin'), M.T1, 'float64');
mp2_ecrire(fichier('T2_ref.bin'), M.T2, 'float64');
mp2_ecrire(fichier('Ainv2_ref.bin'), M.Ainv2, 'float64');

%% 4. Lot V4 : B canaux independants, chacun avec sa graine (SEED + r)
fH = fopen(fichier('H_lot.bin'), 'w', 'ieee-le');
fA = fopen(fichier('Ainv2_lot_ref.bin'), 'w', 'ieee-le');
for r = 1:B
    flux = RandStream('mt19937ar', 'Seed', mod(c.seed + r, 2^32));
    Hr = double(single(randn(flux, R.N, R.K)));
    Mr = mp2_matrices(Hr);
    fwrite(fH, Hr.', 'float32');
    fwrite(fA, Mr.Ainv2.', 'float64');
end
fclose(fH);
fclose(fA);

%% 5. Resultats systeme de reference : NSE2 contre ZF exact
Z = R.H.' * R.Y;
nse = mp2_metriques(R, M.Ainv2 * Z);
zf = mp2_metriques(R, inv(M.A) * Z);

f = fopen(fichier('reference_resume.txt'), 'w');
fprintf(f, 'MP2_TOKEN=%s\nSEED=%d\nMATLAB=%s\n', c.jeton, c.seed, version);
fprintf(f, 'N_BS=%d\nK=%d\nM=%d\nSNR_dB=%g\nvecteurs=%d\nbits=%d\nB_lot=%d\n', ...
    R.N, R.K, R.M, R.SNR, R.nVecteurs, numel(R.bits), B);
fprintf(f, 'rayon_spectral_Dinv_E=%.6f\ncond_A=%.6g\n', M.rayon, cond(M.A));
fprintf(f, 'erreur_relative_Ainv2_vs_inv=%.6e\n', norm(M.Ainv2 - inv(M.A), 'fro') / norm(inv(M.A), 'fro'));
fprintf(f, 'NSE2 : BER=%.6e (%d erreurs), EVM_RMS=%.4f %%, EVM_max=%.4f %%\n', nse.ber, nse.erreurs, nse.evmRMS, nse.evmMax);
fprintf(f, 'ZF   : BER=%.6e (%d erreurs), EVM_RMS=%.4f %%, EVM_max=%.4f %%\n', zf.ber, zf.erreurs, zf.evmRMS, zf.evmMax);
fclose(f);

type(fichier('reference_resume.txt'));
fprintf('Fichiers ecrits dans %s\n', c.reference);
end
