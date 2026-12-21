// Levenberg-Marquardt driver for the universal-BK fitter
// (feat/bk-everywhere).  Included from orbit_fit.cpp at the bottom of
// its `namespace orbit_fit { ... }` block, so all of layup's existing
// Cartesian-side machinery is in scope without forward declarations:
//
//   Observation, FitResult (from detection.cpp / fit_result.cpp)
//   residuals, partials   (from orbit_fit.h)
//   compute_residuals, create_sequences, get_weight_matrix, converged
//                          (from orbit_fit.cpp)
//   bk_basis::*            (from bk_basis.cpp -- included earlier in TU)
//
// The driver mirrors `orbit_fit()` and `run_from_vector_with_initial_guess()`
// but works in BK basis throughout: chain-rules the per-observation
// Cartesian partials produced by `compute_residuals` through the 6x6
// dcart_dbk Jacobian into BK basis, then assembles and solves
// C = B^T W B + lambda I + P_prior in BK coordinates.

// FitResult run_bk_native_fit
//
// See bk_everywhere_design.md for the algorithmic design.

FitResult run_bk_native_fit(
    struct assist_ephem *ephem,
    FitResult initial_guess,
    std::vector<Observation> &detections,
    double mu)
{
    FitResult result;
    result.method = "bk_native";
    result.flag = 1;
    result.epoch = initial_guess.epoch;
    result.csq = HUGE_VAL;
    result.niter = 0;
    // NOTE: this fitter is astrometry-only. It builds exactly two residual rows
    // (RA, Dec) per detection throughout (see the 2*N design matrix below), so
    // ndof = 2 * n_obs - 6. Streak (rate) and radar (delay/Doppler) rows are NOT
    // handled here -- such observations would be treated as plain astrometry and
    // their extra information silently ignored. Use the Cartesian orbit_fit path
    // for those until BK gains rate/radar residual support.
    result.ndof = (int)(2 * (long)detections.size() - 6);
    result.state = initial_guess.state;
    result.cov.fill(0.0);

    if (detections.size() < 3)
    {
        // Not enough observations to constrain a 6-parameter fit.
        return result;
    }

    // ----- Pick a fiducial direction from the observations -----
    std::vector<Eigen::Vector3d> rho_hats;
    rho_hats.reserve(detections.size());
    for (const auto &obs : detections)
    {
        rho_hats.push_back(obs.rho_hat);
    }
    const BKFiducial fid = choose_fiducial(rho_hats);

    // ----- Convert the seed to BK -----
    Eigen::Matrix<double, 6, 1> cart_seed;
    for (int i = 0; i < 6; i++) cart_seed(i) = initial_guess.state[i];
    BKState bk = cartesian_to_bk(cart_seed, fid);
    const BKState bk_seed = bk;

    // ----- Fixed bound-orbit energy prior on gdot -----
    // The width is evaluated once, at the seed. When the seed's tangential rates
    // already exceed escape, sigma_gdot_sq returns +inf. The prior used to be
    // switched off for the whole fit in that case, and such fits stayed unbound:
    // on month-long arcs of distant TNOs, every fit seeded unbound (40 of 65)
    // converged unbound. Use instead the widest width any bound orbit at the
    // seed's distance allows, the escape limit with no tangential motion,
    // sigma^2 = 2 mu gamma^3. It is the weakest prior that still favors a bound
    // orbit.
    double sgsq = sigma_gdot_sq(bk_seed, mu);
    if (!std::isfinite(sgsq) && bk_seed.gamma > 0.0)
    {
        sgsq = 2.0 * mu * bk_seed.gamma * bk_seed.gamma * bk_seed.gamma;
    }
    const double gdot_precision = (std::isfinite(sgsq) && sgsq > 0.0) ? (1.0 / sgsq) : 0.0;
    Eigen::Matrix<double, 6, 6> P_prior = Eigen::Matrix<double, 6, 6>::Zero();
    P_prior(5, 5) = gdot_precision;

    // ----- LM workspace -----
    std::vector<size_t> reverse_in_seq, reverse_out_seq;
    std::vector<size_t> forward_in_seq, forward_out_seq;
    std::vector<double> times(detections.size());
    for (size_t i = 0; i < detections.size(); i++)
    {
        times[i] = detections[i].epoch;
    }
    create_sequences(times, initial_guess.epoch,
                     reverse_in_seq, reverse_out_seq,
                     forward_in_seq, forward_out_seq);

    Eigen::SparseMatrix<double> W = get_weight_matrix(detections);

    std::vector<residuals> resid_vec(detections.size());
    std::vector<partials> partials_vec(detections.size());

    // ----- LM loop -----
    // Initial Marquardt damping and accept threshold are copied verbatim
    // from the Cartesian fitter (orbit_fit at orbit_fit.cpp L553) so the two
    // engines ramp damping identically.  Both numbers are empirical: the
    // ARCSEC_PER_RAD^2 factor is (arcsec-per-radian)^2, which puts lambda on the
    // scale of the chi^2 curvature when residuals are measured in radians,
    // and the /1000 starting offset and the 0.1 gain-ratio accept threshold
    // were tuned for the Cartesian fit's convergence and reused as-is.
    double lambda = (ARCSEC_PER_RAD * ARCSEC_PER_RAD) / 1000.0;
    const double rho_accept = 0.1;
    // Undamped weighted Jacobian [ sqrt(W) B_bk ; sqrt(p) e_gdot ] at the accepted
    // state, for the rank check and the covariance (covariance_from_jacobian).
    Eigen::MatrixXd A_acc;
    bool have_accepted_step = false;

    const size_t iter_max = 100;
    const double eps = 1e-12;
    const Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();

    // Gain ratio and rejection as in the Cartesian fit:
    // a trial bk_acc + dX is scored by its own actual against predicted
    // reduction; a rejected trial returns to bk_acc and is re-solved there with
    // more damping from the stored normal equations (no new integration); and
    // convergence is decided by the undamped step at bk_acc.
    BKState bk_acc = bk;
    double chi2_acc = HUGE_VAL;
    Eigen::Matrix<double, 6, 6> C_data_acc;
    Eigen::Matrix<double, 6, 1> grad_acc;
    Eigen::Matrix<double, 6, 1> dX;
    double pred = 0.0;
    double gain_gn_acc = HUGE_VAL; // g^T N^-1 g at the accepted state
    int n_rej = 0;                 // consecutive rejections there (stall exit, as in orbit_fit.cpp)

    size_t iters;
    for (iters = 0; iters < iter_max; iters++)
    {
        // --- Build the trial Cartesian state from BK ---
        const Eigen::Matrix<double, 6, 1> cart_now = bk_to_cartesian(bk, fid);
        struct reb_particle p0;
        p0.x = cart_now(0);  p0.y = cart_now(1);  p0.z = cart_now(2);
        p0.vx = cart_now(3); p0.vy = cart_now(4); p0.vz = cart_now(5);
        p0.m = 0.0;          p0.r = 0.0;
        p0.ax = 0.0; p0.ay = 0.0; p0.az = 0.0;
        p0.hash = 0;

        // --- Residuals + Cartesian partials via the existing variational pipeline ---
        compute_residuals(ephem, p0, initial_guess.epoch,
                          detections,
                          resid_vec, partials_vec,
                          forward_in_seq, forward_out_seq,
                          reverse_in_seq, reverse_out_seq);

        // --- Assemble B_cart (2N x 6) and the residual vector ---
        const int N = (int)detections.size();
        Eigen::MatrixXd B_cart(2 * N, 6);
        Eigen::VectorXd r_vec(2 * N);
        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < 6; j++)
            {
                B_cart(2 * i, j) = partials_vec[i].x_partials[j];
                B_cart(2 * i + 1, j) = partials_vec[i].y_partials[j];
            }
            r_vec(2 * i) = resid_vec[i].x_resid;
            r_vec(2 * i + 1) = resid_vec[i].y_resid;
        }

        // --- Chain rule: B_bk = B_cart * dcart_dbk(current BK state) ---
        const Eigen::Matrix<double, 6, 6> J = dcart_dbk(bk, fid);
        const Eigen::MatrixXd B_bk = B_cart * J;

        // --- Normal equations in BK basis + fixed prior ---
        const Eigen::MatrixXd Bt = B_bk.transpose();
        const Eigen::MatrixXd BtW = Bt * W;
        const Eigen::Matrix<double, 6, 6> C_data = BtW * B_bk;  // pure data Hessian

        // bk as a 6-vector for the prior-gradient term.  The prior mean is zero
        // (only gdot is constrained), so grad_prior = P_prior * bk_vec.
        Eigen::Matrix<double, 6, 1> bk_vec;
        bk_vec << bk.alpha, bk.beta, bk.gamma, bk.adot, bk.bdot, bk.gdot;
        const Eigen::Matrix<double, 6, 1> grad = BtW * r_vec + P_prior * bk_vec;

        // chi-square including the prior contribution
        const double chi2_data = (r_vec.transpose() * W * r_vec)(0);
        const double chi2_prior = bk_vec.transpose() * P_prior * bk_vec;
        const double chi2_cur = chi2_data + chi2_prior;

        // --- Accept or reject the trial (the seed is accepted as it stands) ---
        bool accept;
        if (!have_accepted_step)
        {
            if (std::isnan(chi2_cur))
            {
                result.exit_reason = LM_EXIT_SEED_NAN;
                break;  // the seed cannot be evaluated: flag stays nonzero
            }
            accept = true;
        }
        else
        {
            accept = pred > 0.0 && (chi2_acc - chi2_cur) > rho_accept * pred;
        }

        if (accept)
        {
            lambda *= 0.5;
            bk_acc = bk;
            chi2_acc = chi2_cur;
            C_data_acc = C_data;
            grad_acc = grad;
            {
                const int nr = (int)B_bk.rows();
                const bool has_prior = gdot_precision > 0.0;
                A_acc.resize(nr + (has_prior ? 1 : 0), 6);
                for (int i = 0; i < nr; i++)
                    A_acc.row(i) = std::sqrt(W.coeff(i, i)) * B_bk.row(i);
                if (has_prior)
                {
                    A_acc.row(nr).setZero();
                    A_acc(nr, 5) = std::sqrt(gdot_precision);
                }
            }
            have_accepted_step = true;
            n_rej = 0;
        }
        else
        {
            lambda *= 2.0;
            n_rej++;
            bk = bk_acc;
        }

        // --- Damped step from the accepted state ---
        dX = (C_data_acc + lambda * I6 + P_prior).colPivHouseholderQr().solve(-grad_acc);

        // --- Convergence (same tests as the Cartesian fit), at each newly
        //     accepted state, on the undamped step there ---
        if (accept)
        {
            const Eigen::Matrix<double, 6, 1> gn =
                (C_data_acc + P_prior).colPivHouseholderQr().solve(-grad_acc);
            const double gain_gn = -grad_acc.dot(gn);
            gain_gn_acc = std::isfinite(gain_gn) ? gain_gn : HUGE_VAL;
            Eigen::MatrixXd gn_mat = gn;
            const bool step_ok = converged(gn_mat, eps, chi2_acc);
            if (step_ok || (std::isfinite(gain_gn) && gain_gn < CHI2_GAIN_TOL))
            {
                result.flag = 0;
                result.exit_reason = step_ok ? LM_EXIT_STEP : LM_EXIT_GAIN;
                result.csq = chi2_acc;
                break;
            }
        }
        else if (n_rej >= STALL_REJECTIONS && gain_gn_acc < CHI2_STALL_TOL)
        {
            result.flag = 0;  // at the minimum to within the noise floor
            result.exit_reason = LM_EXIT_STALL;
            result.csq = chi2_acc;
            break;
        }

        // --- Take the trial step ---
        pred = (dX.transpose() * (lambda * dX - grad_acc))(0, 0);
        bk.alpha += dX(0);
        bk.beta  += dX(1);
        bk.gamma += dX(2);
        bk.adot  += dX(3);
        bk.bdot  += dX(4);
        bk.gdot  += dX(5);
    }

    // Report the last accepted state, whatever ended the loop.
    bk = bk_acc;
    if (result.flag != 0 && have_accepted_step && iters == (size_t)iter_max && gain_gn_acc < CHI2_STALL_TOL)
    {
        result.flag = 0;  // reached iter_max at its minimum
        result.exit_reason = LM_EXIT_ITERMAX_AT_MIN;
        result.csq = chi2_acc;
    }
    else if (result.flag != 0 && iters == (size_t)iter_max)
        result.exit_reason = LM_EXIT_ITERMAX;
    result.gain_gn = (std::isfinite(gain_gn_acc) && gain_gn_acc != HUGE_VAL) ? gain_gn_acc : -1.0;
    result.n_rej = n_rej;

    result.niter = (int)iters;

    // ----- Covariance in BK, then transform to Cartesian -----
    // From a scaled, column-pivoting QR of the undamped weighted Jacobian
    // (including the prior row) rather than by inverting the normal matrix; a
    // converged fit whose scaled Jacobian is rank deficient is flag 11.
    bool rank_deficient = false;
    if (have_accepted_step)
    {
        const JacobianCovariance jc = covariance_from_jacobian(A_acc);
        rank_deficient = !jc.full_rank;
        const Eigen::Matrix<double, 6, 6> cov_bk = jc.cov;
        const Eigen::Matrix<double, 6, 6> J = dcart_dbk(bk, fid);
        const Eigen::Matrix<double, 6, 6> cov_cart = J * cov_bk * J.transpose();
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                result.cov[i * 6 + j] = cov_cart(i, j);
    }

    // Signed for consistency with orbit_fit: the early return above (fewer than 3
    // detections) keeps ndof >= 0 here, but an unsigned 2N - 6 would wrap if that
    // guard ever moved.
    const long ndof = (long)detections.size() * 2 - 6;
    const double thresh = 10.0;
    // ndof == 0 (exactly 3 detections -> 6 equations for 6 parameters) is an
    // exactly-determined fit: reduced chi2 is undefined (csq/0), so skip the
    // quality gate instead of dividing by zero and flagging on inf/nan.
    if (ndof > 0 && (result.csq / (double)ndof) > thresh)
    {
        result.flag = 2;  // "converged" but chi2/dof is too large
    }
    if (rank_deficient && result.flag == 0)
    {
        result.flag = FLAG_RANK_DEFICIENT;
    }

    // ----- Cartesian state of the converged BK fit -----
    const Eigen::Matrix<double, 6, 1> cart_final = bk_to_cartesian(bk, fid);
    for (int i = 0; i < 6; i++)
    {
        result.state[i] = cart_final(i);
    }

    return result;
}

#ifdef Py_PYTHON_H
static void bk_fit_bindings(pybind11::module &m)
{
    namespace py = pybind11;
    m.def("run_bk_native_fit", &run_bk_native_fit,
          py::arg("ephem"),
          py::arg("initial_guess"),
          py::arg("detections"),
          py::arg("mu"),
          "Universal-BK Levenberg-Marquardt orbit fit.  Reuses layup's "
          "Cartesian variational machinery, with chain-rule + bound-orbit "
          "energy prior applied in BK basis.");
}
#endif /* Py_PYTHON_H */
