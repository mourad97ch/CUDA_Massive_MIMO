function M = mp2_matrices(H)
%MP2_MATRICES  Matrices du detecteur NSE d'ordre 2 pour un canal H (256 x 32).
%   A      = H' * H                matrice de Gram, 32 x 32
%   D      = diagonale de A
%   E      = A - D                 partie hors diagonale
%   Dinv   = inverse de D
%   T1     = Dinv * E
%   T2     = T1 * Dinv
%   Ainv2  = Dinv - T2             approximation de Neumann d'ordre 2 de inv(A)
A = H.' * H;
E = A - diag(diag(A));
Dinv = diag(1 ./ diag(A));
T1 = Dinv * E;
T2 = T1 * Dinv;

M.A = A;
M.Dinv = Dinv;
M.E = E;
M.T1 = T1;
M.T2 = T2;
M.Ainv2 = Dinv - T2;
M.rayon = max(abs(eig(T1)));     % la serie de Neumann converge si ce rayon est inferieur a 1
end
