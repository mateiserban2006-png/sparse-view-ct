% the main function, it gets the problem struct and returns the image
% I put comments either before a piece of code or on the same line
function [x, info] = reconstruct(prob)
    % takes everything it needs from the struct
    b = prob.b; % the sinogram
    N = prob.N; % the image is N x N
    angles = prob.angles;
    n_det = prob.n_det; % nr of detectors per angle
    sigma = prob.sigma; % how much noise there is

    % the intensity range, if it's not given it uses 0 and 1
    if isfield(prob, 'x_min')
        x_min = prob.x_min;
    else
        x_min = 0;
    end
    if isfield(prob, 'x_max')
        x_max = prob.x_max;
    else
        x_max = 1;
    end

    m = length(b); % nr of measurements
    ratio = m / (N*N); % how many measurements per unknown we have
    delta = sqrt(m) * sigma; % the expected noise level, for the discrepancy principle

    % picks the parameters based on the ratio
    % the fewer measurements, the more it relies on tv and the more outer loops it does
    % I found these values by testing a lot on the practice data honestly
    if ratio >= 1
        % overdetermined, so cgls alone does almost everything
        cgls_iter = 50;
        tv_lambda = 0.005;
        tv_iter = 20;
        outer_iter = 1;
    elseif ratio >= 0.5
        % slightly underdetermined
        cgls_iter = 15;
        tv_lambda = 0.02;
        tv_iter = 30;
        outer_iter = 3;
    elseif ratio >= 0.18
        % very underdetermined, so few cgls steps and a lot of tv
        cgls_iter = 10;
        tv_lambda = 0.025;
        tv_iter = 40;
        outer_iter = 20;
    else
        % very underdetermined and big image
        cgls_iter = 12;
        tv_lambda = 0.025;
        tv_iter = 50;
        outer_iter = 22;
    end

    x = zeros(N*N, 1); % starts from a black image
    total_k = 0; % counts all the cgls iterations

    % the outer loop, alternates cgls and tv denoising
    for outer = 1:outer_iter
        % cgls on the normal equations, but it starts from the current x
        r = b - forward_op(x, angles, N, n_det); % the residual
        s = adjoint_op(r, angles, N, n_det); % A^T * r
        p = s; % the search direction
        gamma = s' * s;

        for k = 1:cgls_iter
            Ap = forward_op(p, angles, N, n_det);
            alpha = gamma / (Ap' * Ap); % the step size
            x = x + alpha * p;
            r = r - alpha * Ap;
            res = norm(r);

            % discrepancy principle: if the residual reached the noise level
            % it stops, otherwise it would start fitting the noise
            if res <= delta
                break;
            end

            % computes the new direction
            s = adjoint_op(r, angles, N, n_det);
            gamma_new = s' * s;
            p = s + (gamma_new / gamma) * p;
            gamma = gamma_new;
            total_k = total_k + 1;
        end

        % clips the values to the known range, there can't be pixels outside it
        x = max(x_min, min(x_max, x));

        % only after the first loop, it checks what kind of image it is
        if outer == 1
            img = reshape(x, N, N);
            % the differences on rows and on columns, so the gradient
            dx = diff(img, 1, 2);
            dy = diff(img, 1, 1);
            grad_mag = [dx, zeros(N,1)].^2 + [dy; zeros(1,N)].^2;
            % the fraction of almost flat pixels
            frac_flat = sum(grad_mag(:) < 0.001 * max(grad_mag(:))) / numel(grad_mag);
            % if most of it is flat, it's piecewise constant, otherwise it's smooth
            % with very few measurements the image is noisier, so the threshold is bigger
            if ratio < 0.18
                is_piecewise = frac_flat > 0.45;
            else
                is_piecewise = frac_flat > 0.3;
            end
        end

        % tv denoising, the smooth images get half the lambda
        % so they don't turn into flat steps
        if is_piecewise
            x = tv_denoise(x, N, tv_lambda, tv_iter);
        else
            x = tv_denoise(x, N, tv_lambda * 0.5, tv_iter);
        end

        x = max(x_min, min(x_max, x)); % clips again after denoising
    end

    % a few more cgls iterations at the end, to bring back the details
    % that the tv smoothed out
    if ratio >= 1
        final_iter = 15;
    elseif ratio >= 0.5
        final_iter = 5;
    else
        final_iter = 3;
    end

    % same cgls as above, just without the stopping condition
    r = b - forward_op(x, angles, N, n_det);
    s = adjoint_op(r, angles, N, n_det);
    p = s;
    gamma = s' * s;
    for k = 1:final_iter
        Ap = forward_op(p, angles, N, n_det);
        alpha = gamma / (Ap' * Ap);
        x = x + alpha * p;
        r = r - alpha * Ap;
        s = adjoint_op(r, angles, N, n_det);
        gamma_new = s' * s;
        p = s + (gamma_new / gamma) * p;
        gamma = gamma_new;
    end

    % the last clip and it turns the vector back into an image
    x = max(x_min, min(x_max, x));
    x = reshape(x, N, N);
    info.iters = total_k;
end

% tv denoising with gradient descent
% it keeps x close to the original x0, but removes the small variations (the noise)
% and keeps the edges
function x = tv_denoise(x, N, lambda_tv, n_iter)
    x0 = x; % the image before denoising
    dt = 0.08; % the step, if it's bigger it can blow up

    for i = 1:n_iter
        img = reshape(x, N, N);

        % the gradient on x and on y, with 0 on the last column / row
        dx = [diff(img, 1, 2), zeros(N, 1)];
        dy = [diff(img, 1, 1); zeros(1, N)];

        eps = 1e-6; % so it doesn't divide by 0
        norm_g = sqrt(dx.^2 + dy.^2 + eps);

        % normalizes the gradient
        px = dx ./ norm_g;
        py = dy ./ norm_g;

        % the divergence of the normalized gradient, this is the tv direction
        div_p = [px(:,1), diff(px, 1, 2)] + [py(1,:); diff(py, 1, 1)];

        % one step: towards less tv, but without going too far from x0
        x = x + dt * (lambda_tv * div_p(:) - (x - x0));
    end
end
