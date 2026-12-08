function m = mp2_metriques(R, Xhat)
%MP2_METRIQUES  BER et EVM (normalisee par la puissance moyenne de la reference).
v = 2 * (real(Xhat(:)) > 0) + (imag(Xhat(:)) < 0);
bits = [mod(v, 2); floor(v / 2)];
m.erreurs = sum(bits ~= R.bits);
m.ber = m.erreurs / numel(R.bits);
e2 = abs(Xhat(:) - R.X(:)).^2;
p = mean(abs(R.X(:)).^2);
m.evmRMS = 100 * sqrt(mean(e2) / p);
m.evmMax = 100 * sqrt(max(e2) / p);
end
