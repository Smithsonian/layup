#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/Eigenvalues>

#include <pybind11/pybind11.h>

extern "C"
{
#include "rebound.h"
#include "assist.h"
}

#include "predict_result.cpp"

using std::cout;
using namespace Eigen;

double AU_M = 149597870700;
double SPEED_OF_LIGHT = 2.99792458e8 * 86400.0 / AU_M;

namespace orbit_fit
{
    // Does this need to report possible failures?
    int integrate_light_time(struct assist_extras *ax, int np, double t, reb_vec3d r_obs, double lt0, size_t iter, double speed_of_light)
    {

        struct reb_simulation *r = ax->sim;
        struct assist_ephem *ephem = ax->ephem;
        double lt = lt0;
        // Performs the light travel time correction between object and observatory iteratively for the object at a given reference time
        for (int i = 0; i < iter; i++)
        {
            assist_integrate_or_interpolate(ax, t - lt);

            double dx = r->particles[np].x - r_obs.x;
            double dy = r->particles[np].y - r_obs.y;
            double dz = r->particles[np].z - r_obs.z;
            double rho_mag = sqrt(dx * dx + dy * dy + dz * dz);
            if (r->status == REB_STATUS_GENERIC_ERROR)
            {
                // Integrator failed during the light-time iteration; signal failure.
                return 1;
            }

            lt = rho_mag / speed_of_light;
        }

        return 0;
    }

    // Adds the 6 state variational particles (one seeded in each of x,y,z,vx,vy,vz)
    // and, when n_param > 0, that many additional ZERO-seeded variational particles
    // immediately after them. The zero-seed particles are driven purely by the
    // non-gravitational parameter source terms in ASSIST's force routine (set via
    // assist->particle_params), so they integrate d(state)/d(param) -- used to fit
    // non-grav parameters (e.g. A2). They are contiguous, so the param partials
    // live at indices *var+6, *var+7, ... (see issue #351).
    void add_variational_particles(struct reb_simulation *r, size_t np, int *var, int n_param = 0)
    {

        int varx = reb_simulation_add_variation_1st_order(r, np);
        r->particles[varx].x = 1.;

        int vary = reb_simulation_add_variation_1st_order(r, np);
        r->particles[vary].y = 1.;

        int varz = reb_simulation_add_variation_1st_order(r, np);
        r->particles[varz].z = 1.;

        int varvx = reb_simulation_add_variation_1st_order(r, np);
        r->particles[varvx].vx = 1.;

        int varvy = reb_simulation_add_variation_1st_order(r, np);
        r->particles[varvy].vy = 1.;

        int varvz = reb_simulation_add_variation_1st_order(r, np);
        r->particles[varvz].vz = 1.;

        // Parameter variational particles: zero state seed (the param "direction"
        // is set in assist->particle_params by the caller, not here).
        for (int p = 0; p < n_param; p++)
        {
            reb_simulation_add_variation_1st_order(r, np);
        }

        *var = varx;
    }

    // Forward declaration: create_sequences is defined later in this translation
    // unit (in orbit_fit.cpp, which #includes predict.cpp before it), and
    // predict_sequence below uses it to build the sorted forward/backward passes.
    void create_sequences(std::vector<double> &times, double epoch,
                          std::vector<size_t> &reverse_in_seq, std::vector<size_t> &reverse_out_seq,
                          std::vector<size_t> &forward_in_seq, std::vector<size_t> &forward_out_seq);

    // Predict one detection using an EXISTING sim (ax) that already holds the
    // object particle (index 0) and its 6 variational particles (base index var).
    // integrate_light_time advances that sim -- via assist_integrate_or_interpolate
    // -- to this detection's retarded time, so a caller walking a time-sorted
    // sequence integrates the trajectory once and interpolates at each detection
    // instead of re-integrating from the epoch every time. Returns rho_hat and the
    // 2x2 mapped sky covariance B*cov*B^T.
    PredictResult compute_single_predict(struct assist_ephem *ephem,
                                         struct assist_extras *ax,
                                         int var,
                                         Observation this_det,
                                         Eigen::MatrixXd &cov,
                                         Eigen::MatrixXd &obs_cov)
    {
        struct reb_simulation *r = ax->sim;

        double jd_tdb = this_det.epoch;

        double xe = this_det.observer_position[0];
        double ye = this_det.observer_position[1];
        double ze = this_det.observer_position[2];

        reb_vec3d r_obs = {xe, ye, ze};
        double t_obs = jd_tdb - ephem->jd_ref;

        int j = 0;
        integrate_light_time(ax, j, t_obs, r_obs, 0.0, 4, SPEED_OF_LIGHT);

        double rho_x = r->particles[j].x - xe;
        double rho_y = r->particles[j].y - ye;
        double rho_z = r->particles[j].z - ze;
        double rho = sqrt(rho_x * rho_x + rho_y * rho_y + rho_z * rho_z);

        rho_x /= rho;
        rho_y /= rho;
        rho_z /= rho;

        Eigen::Vector3d rho_matrix;
        rho_matrix.x() = rho_x;
        rho_matrix.y() = rho_y;
        rho_matrix.z() = rho_z;

        Eigen::Vector3d Av = a_vec_from_rho_hat(rho_matrix);
        Eigen::Vector3d Dv = d_vec_from_rho_hat(rho_matrix);

        double Ax = Av.x();
        double Ay = Av.y();
        double Az = Av.z();

        double Dx = Dv.x();
        double Dy = Dv.y();
        double Dz = Dv.z();

        // Calculate the partial deriviatives of the model
        // observations with respect to the fitted parameters: the 6 initial
        // conditions, then any non-gravitational amplitudes. `cov` sets how many
        // there are; their variational particles are contiguous from `var`
        // (add_variational_particles), so particle var+i is parameter i.
        const size_t npar = (size_t)cov.rows();
        std::vector<double> dxk(npar), dyk(npar), dzk(npar);
        std::vector<double> drho_x(npar), drho_y(npar), drho_z(npar);

        for (size_t i = 0; i < npar; i++)
        {
            size_t vn = var + i;
            dxk[i] = r->particles[vn].x;
            dyk[i] = r->particles[vn].y;
            dzk[i] = r->particles[vn].z;
        }

        double invd = 1. / rho;

        std::vector<double> ddist(npar), dx_resid(npar), dy_resid(npar);
        for (size_t i = 0; i < npar; i++)
        {
            // Derivative of topocentric distance w.r.t. parameters
            ddist[i] = rho_x * dxk[i] + rho_y * dyk[i] + rho_z * dzk[i];

            drho_x[i] = dxk[i] * invd - rho_x * invd * ddist[i] - r->particles[0].vx * ddist[i] * invd / SPEED_OF_LIGHT;
            drho_y[i] = dyk[i] * invd - rho_y * invd * ddist[i] - r->particles[0].vy * ddist[i] * invd / SPEED_OF_LIGHT;
            drho_z[i] = dzk[i] * invd - rho_z * invd * ddist[i] - r->particles[0].vz * ddist[i] * invd / SPEED_OF_LIGHT;

            dx_resid[i] = -(drho_x[i] * Ax + drho_y[i] * Ay + drho_z[i] * Az);
            dy_resid[i] = -(drho_x[i] * Dx + drho_y[i] * Dy + drho_z[i] * Dz);
        }

        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> B;
        B.resize(2, npar);

        for (size_t jj = 0; jj < npar; jj++)
        {
            B(0, jj) = dx_resid[jj];
            B(1, jj) = dy_resid[jj];
        }

        obs_cov = B * cov * B.transpose();

        PredictResult result;
        result.rho[0] = rho_x;
        result.rho[1] = rho_y;
        result.rho[2] = rho_z;
        result.obs_cov[0] = obs_cov(0, 0);
        result.obs_cov[1] = obs_cov(0, 1);
        result.obs_cov[2] = obs_cov(1, 0);
        result.obs_cov[3] = obs_cov(1, 1);
        result.epoch = jd_tdb;

        return result;
    }

    // The indices (0=A1, 1=A2, 2=A3) of the amplitudes a fit solved for, in the
    // order the fit put them in its parameter vector.
    static std::vector<int> nongrav_active(const FitResult &fit)
    {
        std::vector<int> active;
        for (int i = 0; i < 3; i++)
            if (fit.nongrav_mask & (1 << i))
                active.push_back(i);
        return active;
    }

    // Number of amplitude parameters a prediction can carry for this fit: all of
    // the fitted ones when the fit came with their covariance (ng_cov), else
    // none. A row written before the joint covariance was saved has no ng_cov,
    // and then the prediction maps the 6x6 state covariance alone, as before.
    static int nongrav_cov_params(const FitResult &fit)
    {
        std::vector<int> active = nongrav_active(fit);
        if (active.empty())
            return 0;
        for (int p : active)
            if (!(fit.ng_cov[p * 3 + p] > 0.0))
                return 0;
        return (int)active.size();
    }

    // The (6+n) x (6+n) joint covariance of state and the first n fitted
    // amplitudes: the caller's 6x6 state block, with the cross and amplitude
    // blocks from the fit. n == 0 returns the state block unchanged.
    static Eigen::MatrixXd joint_covariance(const FitResult &fit,
                                            const Eigen::MatrixXd &cov6, int n)
    {
        if (n == 0)
            return cov6;
        std::vector<int> active = nongrav_active(fit);
        Eigen::MatrixXd C = Eigen::MatrixXd::Zero(6 + n, 6 + n);
        C.topLeftCorner(6, 6) = cov6.topLeftCorner(6, 6);
        for (int k = 0; k < n; k++)
        {
            for (int i = 0; i < 6; i++)
            {
                C(i, 6 + k) = fit.ng_cross[i * 3 + active[k]];
                C(6 + k, i) = C(i, 6 + k);
            }
            for (int l = 0; l < n; l++)
                C(6 + k, 6 + l) = fit.ng_cov[active[k] * 3 + active[l]];
        }
        return C;
    }

    // Enable ASSIST's Marsden non-gravitational force on a prediction simulation,
    // mirroring what the fit does (orbit_fit.cpp, issue #351). Without this a
    // prediction propagates gravity-only even when the fit solved for A1/A2/A3,
    // so the predicted position -- and the covariance mapped about it -- are wrong
    // for any non-gravitationally fitted object (issue #522).
    //
    // `pp` must outlive every integration on this simulation: ASSIST holds the
    // pointer, it does not copy. The caller owns it.
    //
    // The g(r) law is the one the fit used (fit.gofr). When n_param > 0 the
    // simulation also holds that many parameter variational particles right
    // after the 6 state ones (add_variational_particles); each is pointed along
    // its amplitude here, so it integrates d(state)/dA as in the fit.
    static void apply_nongrav_from_fit(struct assist_extras *ax,
                                       const FitResult &fit,
                                       std::vector<double> &pp,
                                       size_t n_particles,
                                       int n_param = 0)
    {
        if (fit.nongrav_mask == 0)
            return;
        ax->forces = (enum ASSIST_FORCES)(ax->forces | ASSIST_FORCE_NON_GRAVITATIONAL);
        ax->alpha = fit.gofr[0]; ax->nm = fit.gofr[1]; ax->nn = fit.gofr[2];
        ax->nk = fit.gofr[3]; ax->r0 = fit.gofr[4];
        pp.assign(3 * n_particles, 0.0);
        pp[0] = (fit.nongrav_mask & 1) ? fit.a1 : 0.0;
        pp[1] = (fit.nongrav_mask & 2) ? fit.a2 : 0.0;
        pp[2] = (fit.nongrav_mask & 4) ? fit.a3 : 0.0;
        std::vector<int> active = nongrav_active(fit);
        const size_t nreal = 1;
        for (int k = 0; k < n_param; k++)
            pp[3 * (nreal + 6 + k) + active[k]] = 1.0;
        ax->particle_params = pp.data();
    }

    PredictResult predict(struct assist_ephem *ephem,
                          struct reb_particle p0, double epoch,
                          Observation this_det,
                          Eigen::MatrixXd &cov,
                          Eigen::MatrixXd &obs_cov,
                          const FitResult *fit = nullptr)
    {

        // Takes an ephemeris object, a simulation,
        // a detection/observation (only the time and observatory
        // state matter), and an orbit covariance
        // as arguments.
        // Returns the model observation, the partials, and
        // the observation covariance.

        // Pass in this simulation stuff to keep it flexible
        struct reb_simulation *r = reb_simulation_create();
        apply_ias15_min_dt(r);
        struct assist_extras *ax = assist_attach(r, ephem);
        apply_ias15_adaptive_mode(r);  // after attach: ASSIST forces mode 1

        // 0. Set initial time, relative to ephem->jd_ref
        r->t = epoch - ephem->jd_ref;

        // 1. Add the main particle to the REBOUND simulation.
        reb_simulation_add(r, p0);

        // 2. incorporate the variational particles, with one per fitted
        //    amplitude when the fit carries their covariance.
        const int n_param = fit ? nongrav_cov_params(*fit) : 0;
        int var;
        add_variational_particles(r, 0, &var, n_param);

        // issue #522: propagate with the fitted non-gravitational acceleration if
        // one was supplied. pp must outlive the integration below.
        std::vector<double> pp;
        if (fit)
            apply_nongrav_from_fit(ax, *fit, pp, 1 + (size_t)r->N_var, n_param);

        Eigen::MatrixXd Cj = fit ? joint_covariance(*fit, cov, n_param) : cov;
        PredictResult result = compute_single_predict(ephem, ax, var, this_det, Cj, obs_cov);

        assist_free(ax);
        reb_simulation_free(r);

        return result;
    }


    PredictResult predict_from_fit_result(struct assist_ephem *ephem,
                                          FitResult fit,
                                          Observation obs_position,
                                          Eigen::MatrixXd &cov,
                                          Eigen::MatrixXd &obs_cov)
    {
        struct reb_particle particle;
        particle.x = fit.state[0];
        particle.y = fit.state[1];
        particle.z = fit.state[2];
        particle.vx = fit.state[3];
        particle.vy = fit.state[4];
        particle.vz = fit.state[5];

        PredictResult res = predict(
            ephem,
            particle,
            fit.epoch,
            obs_position,
            cov,
            obs_cov,
            &fit);

        return res;
    }

    // Predict a whole sorted sub-sequence of detections against ONE sim: add the
    // object + variational particles once and walk in_seq (which the caller has
    // ordered so its epochs are monotonic away from the fit epoch), writing each
    // result into its original slot out_seq[i]. compute_single_predict advances the
    // sim via integrate_or_interpolate, so the trajectory is integrated once for
    // the whole pass.
    void predict_sequence_pass(struct assist_ephem *ephem,
                               struct reb_particle p0, double epoch,
                               std::vector<Observation> &detections,
                               Eigen::MatrixXd &cov,
                               std::vector<PredictResult> &results,
                               std::vector<size_t> &in_seq,
                               std::vector<size_t> &out_seq,
                               const FitResult &fit)
    {
        if (in_seq.empty())
            return;

        struct reb_simulation *r = reb_simulation_create();
        apply_ias15_min_dt(r);
        struct assist_extras *ax = assist_attach(r, ephem);
        apply_ias15_adaptive_mode(r);  // after attach: ASSIST forces mode 1

        r->t = epoch - ephem->jd_ref;
        reb_simulation_add(r, p0);
        // One variational particle per fitted amplitude when the fit carries
        // their covariance, so the predicted uncertainty includes them and their
        // correlation with the state.
        const int n_param = nongrav_cov_params(fit);
        int var;
        add_variational_particles(r, 0, &var, n_param);
        // issue #522: propagate with the fitted non-gravitational acceleration,
        // not gravity-only. pp must outlive the integrations below.
        std::vector<double> pp;
        apply_nongrav_from_fit(ax, fit, pp, 1 + (size_t)r->N_var, n_param);

        Eigen::MatrixXd Cj = joint_covariance(fit, cov, n_param);
        Eigen::MatrixXd obs_cov(2, 2);
        for (size_t i = 0; i < in_seq.size(); ++i)
        {
            Observation this_det = detections[in_seq[i]];
            results[out_seq[i]] = compute_single_predict(ephem, ax, var, this_det, Cj, obs_cov);
        }

        assist_free(ax);
        reb_simulation_free(r);
    }

    // Predict a sequence of detections against one orbit. Rather than a fresh
    // integration from the epoch per detection, split them into those after the
    // epoch (marched forward) and before it (marched backward), each sorted so the
    // pass is monotonic and the trajectory is integrated once per direction (via
    // integrate_or_interpolate). Each detection keeps its own observer position, so
    // a single call may mix observatories. Results are returned in input order.
    std::vector<PredictResult> predict_sequence(struct assist_ephem *ephem,
                                                FitResult fit,
                                                std::vector<Observation> &detections,
                                                Eigen::MatrixXd &cov)
    {
        struct reb_particle p0 = {0};
        p0.x = fit.state[0];
        p0.y = fit.state[1];
        p0.z = fit.state[2];
        p0.vx = fit.state[3];
        p0.vy = fit.state[4];
        p0.vz = fit.state[5];
        double epoch = fit.epoch;

        size_t N = detections.size();
        std::vector<PredictResult> results(N);

        std::vector<double> times(N);
        for (size_t i = 0; i < N; ++i)
            times[i] = detections[i].epoch;

        std::vector<size_t> forward_in_seq, forward_out_seq, reverse_in_seq, reverse_out_seq;
        create_sequences(times, epoch,
                         reverse_in_seq, reverse_out_seq,
                         forward_in_seq, forward_out_seq);

        predict_sequence_pass(ephem, p0, epoch, detections, cov, results,
                              forward_in_seq, forward_out_seq, fit);
        predict_sequence_pass(ephem, p0, epoch, detections, cov, results,
                              reverse_in_seq, reverse_out_seq, fit);

        return results;
    }

    Eigen::MatrixXd numpy_to_eigen(std::vector<double> arr, size_t m, size_t n)
    {
        // Utility function to convert a numpy array to an Eigen matrix
        // Convert a 1D array to a 2D Eigen matrix
        // Assuming arr is of size m*n
        if (arr.size() != m * n)
        {
            throw std::invalid_argument("Array size does not match the specified dimensions.");
        }

        Eigen::MatrixXd result(m, n);
        for (size_t i = 0; i < m; i++)
        {
            for (size_t j = 0; j < n; j++)
            {
                result(i, j) = arr[i * n + j];
            }
        }
        return result;
    }

    static void predict_bindings(py::module &m)
    {
        py::class_<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>(m, "MatrixXd")
            .def(py::init<>());
        m.def("predict", &orbit_fit::predict, R"pbdoc(predict)pbdoc");
        m.def("predict_sequence", &orbit_fit::predict_sequence, R"pbdoc(predict_sequence)pbdoc");
        m.def("numpy_to_eigen", &orbit_fit::numpy_to_eigen, R"pbdoc(numpy_to_eigen)pbdoc");
    }
} // namespace orbit_fit
