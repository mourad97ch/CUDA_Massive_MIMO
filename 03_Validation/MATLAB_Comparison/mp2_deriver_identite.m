function [jeton, seed] = mp2_deriver_identite()
%MP2_DERIVER_IDENTITE  Derive MP2_TOKEN et SEED des 8 chiffres du code permanent.
%   Les chiffres sont lus dans la variable d'environnement GEI1084_PC8 et ne sont ni affiches ni ecrits.
%   Regle (aucune formule trouvee dans les documents fournis ; reprise de la formule du lab 6) :
%     empreinte = FNV-1a (32 bits) des 8 chiffres
%     MP2_TOKEN = "MP2-" suivi de l'empreinte en hexadecimal
%     SEED      = (empreinte XOR 0x6A09E667) AND 0x7FFFFFFF
chiffres = getenv('GEI1084_PC8');
assert(~isempty(regexp(chiffres, '^\d{8}$', 'once')), ...
    'Definir localement GEI1084_PC8 avec les 8 chiffres du code permanent.');
h = uint64(2166136261);
for c = uint8(chiffres)
    h = bitxor(h, uint64(c));
    h = bitand(h * uint64(16777619), uint64(4294967295));   % produit exact en uint64
end
jeton = sprintf('MP2-%08X', h);
seed = double(bitand(bitxor(h, uint64(1779033703)), uint64(2147483647)));
fprintf('MP2_TOKEN=%s\nSEED=%d\n', jeton, seed);
end
