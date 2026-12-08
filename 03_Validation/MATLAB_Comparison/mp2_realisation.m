function R = mp2_realisation(seed)
%MP2_REALISATION  Realisation figee : canal, symboles, bruit et signal recu.
%   Le meme SEED redonne toujours les memes donnees.
%   Adapte du script de l'enseignant uplink_massive_MIMO_detection.m :
%   graine explicite, et qammod / awgn remplaces par du code simple (sans Communications Toolbox).

N = 256;        % antennes
K = 32;         % utilisateurs
M = 4;          % 4-QAM
k = 2;          % bits par symbole
SNR = 15;       % dB
nVecteurs = 3000;

rng(seed, 'twister');

% 1. bits, puis symboles 4-QAM (K symboles par vecteur)
bits = randi([0 1], nVecteurs * k * K, 1);
valeurs = reshape(bits, [], k) * [1; 2];
X = reshape(mp2_qam4_mod(valeurs), K, nVecteurs);

% 2. canal reel, arrondi pour etre exact en simple precision (float de CUDA)
H = double(single(randn(N, K)));

% 3. signal recu avec bruit blanc gaussien
Y0 = H * X;
snr = SNR + 10 * log10(k);
variance = mean(abs(Y0(:)).^2) / 10^(snr / 10);
bruit = sqrt(variance / 2) * (randn(N, nVecteurs) + 1i * randn(N, nVecteurs));

R.seed = seed;
R.N = N;  R.K = K;  R.M = M;  R.SNR = SNR;  R.nVecteurs = nVecteurs;
R.bits = bits;  R.X = X;  R.H = H;  R.bruit = bruit;  R.Y = Y0 + bruit;
end
