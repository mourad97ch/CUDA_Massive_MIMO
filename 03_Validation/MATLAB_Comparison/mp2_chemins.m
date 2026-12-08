function c = mp2_chemins()
%MP2_CHEMINS  Dossiers du depot, jeton et graine (lus dans 05_Reproducibility/MP2_identity.txt).
dossier = fileparts(mfilename('fullpath'));
c.racine = fileparts(fileparts(dossier));
c.comparaison = dossier;
c.reference = fullfile(dossier, 'reference');
c.systeme = fullfile(c.racine, '03_Validation', 'System_Level');

texte = fileread(fullfile(c.racine, '05_Reproducibility', 'MP2_identity.txt'));
seed = regexp(texte, 'SEED\s*=\s*(\d+)', 'tokens', 'once');
jeton = regexp(texte, 'MP2_TOKEN\s*=\s*(\S+)', 'tokens', 'once');
assert(~isempty(seed) && ~isempty(jeton), 'MP2_TOKEN ou SEED manquant dans MP2_identity.txt.');
c.seed = str2double(seed{1});
c.jeton = jeton{1};
end
