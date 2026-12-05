function ttc_tv_octave(input_path, upstream, output_path)
% TTC-TV control: run the released tencom_TV.m of Ko et al. on one exported mask.
% The released solver is called unchanged; only the inputs are adapted.
warning('off', 'Octave:shadowed-function');
addpath(upstream);
S = load(input_path);
n = S.n(:)'; d = numel(n); Kn = S.kn(:); y = S.y(:); N = numel(y);
lambdas = S.lambdas(:)'; ranks = S.rank_profiles; idf = S.idf(:)';
Init.core = double(S.init); Init.r = [1 1];

% Decode only observed entries, in the same column-major order as the solver.
u = cell(1, d);
stride = 1;
for k = 1:d
  u{k} = zeros(N, n(k));
  index = mod(floor((Kn - 1) / stride), n(k)) + 1;
  u{k}(sub2ind([N n(k)], (1:N)', index)) = 1;
  stride = stride * n(k);
end

n_lambda = numel(lambdas); n_rank = size(ranks, 1);
pred = zeros(n_lambda, n_rank, numel(S.test));
residual = zeros(n_lambda, n_rank); tv = zeros(n_lambda, n_rank, 2);
seconds = zeros(n_lambda, n_rank);
for j = 1:n_rank
  rng(S.seed, 'twister');
  init = mpsvd_op(Init, n', ranks(j, :));
  for i = 1:n_lambda
    rng(S.seed, 'twister');
    start = tic;
    TN = tencom_TV(y', u, ranks(j, :), init, Kn, idf, [lambdas(i) lambdas(i)], S.maxitr);
    seconds(i, j) = toc(start);
    full = contract(TN);
    pred(i, j, :) = reshape(full(S.test(:)), [1 1 numel(S.test)]);
    residual(i, j) = norm(y(:) - full(Kn(:))) / norm(y);
    % Total variation along the two physical ordered axes; padding excluded.
    X = reshape(full, prod(n(1:2)), prod(n(3:4)), n(5));
    real1 = S.real(1); real2 = S.real(2);
    X = X(1:real1, 1:real2, :);
    difference = diff(X, 1, 1);
    tv(i, j, 1) = sum(sum(sum(difference .* difference)));
    difference = diff(X, 1, 2);
    tv(i, j, 2) = sum(sum(sum(difference .* difference)));
  end
end
save('-v7', output_path, 'pred', 'residual', 'tv', 'seconds');
end
