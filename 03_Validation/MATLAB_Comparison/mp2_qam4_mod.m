function s = mp2_qam4_mod(v)
%MP2_QAM4_MOD  4-QAM : 0 -> -1+1i, 1 -> -1-1i, 2 -> 1+1i, 3 -> 1-1i (ordre de qammod pour M = 4).
re = 2 * floor(v / 2) - 1;
im = 1 - 2 * mod(v, 2);
s = complex(re, im);
end
