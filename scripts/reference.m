% MATLAB / Octave: independent direct sparse solve for SMALL tests.
% Set the file path here, then run reference.m from the project directory.
path = 'tests/poisson2d_7.csr';
fid = fopen(path, 'r');
assert(fid >= 0, 'Cannot open input');
n = fscanf(fid, '%d', 1);
nz = fscanf(fid, '%d', 1);
rp = fscanf(fid, '%d', n+1);
ci = fscanf(fid, '%d', nz);
v = fscanf(fid, '%f', nz);
b = fscanf(fid, '%f', n);
fclose(fid);
ii = zeros(nz,1);
for i = 1:n
    ii(rp(i)+1:rp(i+1)) = i;
end
A = sparse(ii,ci+1,v,n,n);
x = A\b;
dlmwrite('results/matlab_solution.txt', x, 'precision', '%.17g');
fprintf('Relative residual: %.3e\n', norm(A*x-b)/max(norm(b),eps));
% Compare any implementation's saved vector:
% xc = load('results/demo_pthread.txt');
% fprintf('Relative solution difference: %.3e\n', norm(x-xc)/max(1,norm(x)));
