function mp2_comparer(version, dossierCUDA, tolerance, flux)
%MP2_COMPARER  Compare les sorties CUDA a la reference MATLAB et ecrit le CSV de validation.
%   mp2_comparer('v1', dossier)             Dinv.bin, T1.bin, T2.bin, Ainv2.bin
%   mp2_comparer('v2', dossier)             Ainv2.bin   (de meme pour 'v3')
%   mp2_comparer('v4', dossier, tol, flux)  Ainv2_lot.bin pour 'flux' = 1, 2 ou 4 streams
%   tolerance : seuil sur l'erreur relative de Frobenius (1e-5 par defaut, a justifier).
if nargin < 3 || isempty(tolerance), tolerance = 1e-5; end
c = mp2_chemins();
K = 32;
version = lower(version);

if strcmp(version, 'v4')
    assert(nargin == 4 && any(flux == [1 2 4]), 'V4 : preciser flux = 1, 2 ou 4.');
    lignes = comparer_lot(c, dossierCUDA, tolerance, flux, K);
    entete = 'case_id,stream_configuration,max_abs_error,relative_frobenius_error,status';
    fichier = fullfile(c.comparaison, 'v4_batch_validation.csv');
    lignes = [anciennes_lignes(fichier, flux), lignes];   % garde les autres configurations de flux
else
    assert(any(strcmp(version, {'v1', 'v2', 'v3'})), 'Version inconnue : %s', version);
    noms = {'Ainv2'};
    if strcmp(version, 'v1'), noms = {'Dinv', 'T1', 'T2', 'Ainv2'}; end
    lignes = comparer_matrices(c, dossierCUDA, tolerance, noms, K);
    entete = 'quantity,max_abs_error,relative_frobenius_error,status';
    fichier = fullfile(c.comparaison, [version '_validation.csv']);
end

f = fopen(fichier, 'w');
fprintf(f, '%s\n', entete, lignes{:});
fclose(f);
type(fichier);
nbEchecs = sum(endsWith(lignes, 'FAIL'));
fprintf('%d ligne(s), %d FAIL (tolerance %.1e)\n', numel(lignes), nbEchecs, tolerance);
end

% ---------------------------------------------------------------------------------------------

function [emax, erel, statut] = erreurs(X, ref, tolerance)
%ERREURS  Erreur maximale, erreur relative de Frobenius et PASS / FAIL.
emax = max(abs(X(:) - ref(:)));
erel = norm(X - ref, 'fro') / norm(ref, 'fro');
if erel <= tolerance, statut = 'PASS'; else, statut = 'FAIL'; end
end

function lignes = comparer_matrices(c, dossierCUDA, tolerance, noms, K)
lignes = cell(1, numel(noms));
for j = 1:numel(noms)
    ref = mp2_lire(fullfile(c.reference, [noms{j} '_ref.bin']), K, K, 'float64');
    X = mp2_lire(fullfile(dossierCUDA, [noms{j} '.bin']), K, K, 'float32');
    [emax, erel, statut] = erreurs(X, ref, tolerance);
    lignes{j} = sprintf('%s,%.9g,%.9g,%s', noms{j}, emax, erel, statut);
end
end

function lignes = comparer_lot(c, dossierCUDA, tolerance, flux, K)
octets = dir(fullfile(c.reference, 'Ainv2_lot_ref.bin')).bytes;
B = octets / (8 * K * K);                      % nombre de canaux du lot
ref = mp2_lire(fullfile(c.reference, 'Ainv2_lot_ref.bin'), B * K, K, 'float64');
X = mp2_lire(fullfile(dossierCUDA, 'Ainv2_lot.bin'), B * K, K, 'float32');
lignes = cell(1, B);
for r = 1:B
    lignes_r = (r - 1) * K + (1:K);            % bloc 32 x 32 du canal r
    [emax, erel, statut] = erreurs(X(lignes_r, :), ref(lignes_r, :), tolerance);
    lignes{r} = sprintf('%d,streams_%d,%.9g,%.9g,%s', r, flux, emax, erel, statut);
end
end

function lignes = anciennes_lignes(fichier, fluxARemplacer)
%ANCIENNES_LIGNES  Lignes deja presentes pour les autres configurations de flux.
lignes = {};
if ~exist(fichier, 'file'), return; end
toutes = regexp(fileread(fichier), '[^\r\n]+', 'match');
toutes = toutes(2:end);                        % sans l'entete
gardees = ~contains(toutes, sprintf(',streams_%d,', fluxARemplacer));
lignes = toutes(gardees);
end
