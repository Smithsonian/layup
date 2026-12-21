// Core orbit-fit routines: residuals, partials, and the
// Levenberg-Marquardt driver (plus Gauss-seeded segment fitting).

#include <iostream>
#include <cstdlib>
#include <cstdio>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <complex>
#include <pybind11/pybind11.h>
#include <string>
#include <cstring>
#include <vector>
#include <algorithm>
#include <random>
#include <variant>
#include <optional>
#include <limits>

#include "orbit_fit.h"
#include "bk_basis.cpp"
#include "../gauss/gauss.cpp"

extern "C" {
#include "rebound.h"
#include "assist.h"
}

namespace orbit_fit
{
    // Optional floor on the IAS15 adaptive step size, in days. When > 0,
    // every freshly-created REBOUND sim has its ri_ias15.min_dt set to
    // this value so the integrator stops shrinking its step below the
    // floor during close encounters. The trade-off is accuracy:
    // truncating IAS15's adaptive control during a real close
    // encounter introduces error in the encounter geometry, but for
    // the LM-picker use case this is acceptable — a wildly-wrong
    // Gauss root sent through a close approach just needs to report
    // "big residual," not a precise integration.
    //
    // Default 0 means "no floor" (historical behavior). Setting
    // 1e-3 days (≈86 s) bounds the worst-case LM iteration to
    // O(arc_days / 1e-3) integrator steps, which kills the hours-long
    // grinds on phantom inner-SS roots and costs <a few arcsec on
    // real well-behaved orbits.
    static double g_ias15_min_dt_days = 0.0;

    inline void set_ias15_min_dt(double v) { g_ias15_min_dt_days = v; }
    inline double get_ias15_min_dt(void)   { return g_ias15_min_dt_days; }

    static inline void apply_ias15_min_dt(struct reb_simulation *r) {
        if (g_ias15_min_dt_days > 0.0)
            r->ri_ias15.min_dt = g_ias15_min_dt_days;
    }

    // Optional override of IAS15's adaptive step-size controller.
    // assist_attach() forces ri_ias15.adaptive_mode = 1 (the legacy
    // controller); setting this global to a non-negative value
    // overrides it on every freshly-attached sim. adaptive_mode = 2 is
    // the newer (Pham, Rein & Spiegel 2024) controller, which Hanno
    // Rein suggested (PR 324 review) may handle close-Earth encounters
    // more gracefully than the min-dt floor. Because assist_attach sets
    // the legacy value, apply_ias15_adaptive_mode() must run *after*
    // assist_attach, not before like apply_ias15_min_dt.
    //
    // Default 2 selects the newer (Pham, Rein & Spiegel 2024) controller on
    // every freshly-attached sim: it steps through close-Earth encounters
    // gracefully, whereas the legacy controller (mode 1) drives dt -> 0 and can
    // hang the fit, at no accuracy cost (correctness is mode-independent).
    // Set to -1 to leave ASSIST's legacy choice untouched, or 1 to force it.
    static int g_ias15_adaptive_mode = 2;

    inline void set_ias15_adaptive_mode(int m) { g_ias15_adaptive_mode = m; }
    inline int  get_ias15_adaptive_mode(void)  { return g_ias15_adaptive_mode; }

    static inline void apply_ias15_adaptive_mode(struct reb_simulation *r) {
        if (g_ias15_adaptive_mode >= 0)
            r->ri_ias15.adaptive_mode = g_ias15_adaptive_mode;
    }
}

#include "predict.cpp"

using std::cout;
namespace py = pybind11;

namespace orbit_fit
{
    // Placeholder amplitude (au/day^2) used to keep a non-grav parameter's column
    // non-degenerate when its seed is zero; see the seeding loop in orbit_fit.
    static constexpr double NONGRAV_SEED_PLACEHOLDER = 1e-20;

    // Arcseconds per radian (180*3600/pi). Converts astrometric/rate
    // uncertainties from arcseconds to radians and scales residuals for display.
    static constexpr double ARCSEC_PER_RAD = 206265.0;

    // Sun's gravitational parameter, au^3/day^2. Used only for the Shapiro delay,
    // whose coefficient 2*GM/c^3 works out to 1.1402e-10 d = 9.851 us.
    static constexpr double GM_SUN_AU3_D2 = 2.9591220828559115e-4;


    // Geometry shared by all three observable residual paths, computed once by
    // compute_single_residuals after the light-time integration: the unit
    // line-of-sight rho_hat, the topocentric distance, and the per-parameter
    // variational position partials (dxk/dyk/dzk) and their range projection
    // (ddist[i] = rho_hat . d r_obj / d param_i). Sized for the max parameter
    // count (6 state + up to 3 non-grav A1/A2/A3); npar selects how many are active.
    struct ResidualGeometry
    {
        double rho_x, rho_y, rho_z; // rho_hat (unit line of sight)
        double rho, invd;           // topocentric distance and 1/rho
        double dxk[9], dyk[9], dzk[9];
        double ddist[9];
    };

    // ---- Radar (delay / Doppler) residuals + partials ----
    // Monostatic two-leg light time. The down leg (integrate_light_time in the
    // caller) put the asteroid at the bounce time using the station at the
    // receive epoch. The up leg was transmitted ~one round-trip earlier, when the
    // station had moved (Earth orbital motion ~30 km/s + rotation): ignoring this
    // biases real radar by thousands of us in delay and ~100 Hz in Doppler, far
    // above the ~1 us / sub-Hz measurement precision (quantified against (99942)
    // Apophis; see ISSUE_146_RADAR_DESIGN.md and
    // ISSUE_146_radar_realdata_crosscheck.py). We add the up leg by Taylor-
    // extrapolating the station state (pos+vel) to the transmit time t_obs - tau
    // using the observer acceleration supplied from Python. Shapiro (relativistic)
    // delay (~2 us here) is the next refinement.
    void compute_radar_residuals(struct assist_ephem *ephem, struct reb_simulation *r,
                                 const Observation &this_det,
                                 int var, int npar, const ResidualGeometry &g,
                                 residuals &resid, partials &parts)
    {
        const RadarObservation &rd = std::get<RadarObservation>(this_det.observation_type);

        double xe = this_det.observer_position[0];
        double ye = this_det.observer_position[1];
        double ze = this_det.observer_position[2];

        double vax = r->particles[0].vx, vay = r->particles[0].vy, vaz = r->particles[0].vz;
        double vox = this_det.observer_velocity[0];
        double voy = this_det.observer_velocity[1];
        double voz = this_det.observer_velocity[2];
        double vrx = vax - vox, vry = vay - voy, vrz = vaz - voz; // v_rel

        double q = g.rho_x * vrx + g.rho_y * vry + g.rho_z * vrz;     // one-way range rate
        double q_ast = g.rho_x * vax + g.rho_y * vay + g.rho_z * vaz; // asteroid-only (light time)
        double ltdenom = 1.0 + q_ast / SPEED_OF_LIGHT;

        // Bounce point (asteroid at the down-leg retarded time) and observer
        // acceleration for the up-leg station extrapolation.
        double rbx = r->particles[0].x, rby = r->particles[0].y, rbz = r->particles[0].z;
        double aox = this_det.observer_acceleration[0];
        double aoy = this_det.observer_acceleration[1];
        double aoz = this_det.observer_acceleration[2];

        // Up-leg light time. rho is the converged down-leg distance from the
        // caller. Two ways to place the transmitting station:
        //
        //   supplied (issue #528): the caller evaluated the transmitting antenna
        //   at the transmit epoch, t_receive - tau, and passed its state. Exact,
        //   and correct for a bistatic measurement, where the transmitter is not
        //   the antenna that received. Feeding a bistatic row through the
        //   fallback below is a large error: on (6489) Golevka the modelled
        //   Doppler is wrong by ~125 sigma per point, and all 20 of its bistatic
        //   rows are Doppler-only.
        //
        //   fallback: Taylor-extrapolate the receive station back by the round
        //   trip. Correct only when TX == RX, and truncated -- the neglected
        //   velocity term is 2.2e-3 m/s over Golevka's ~47 s round trip.
        //
        // Either way rtx_* holds the transmit-time station position, which the
        // up leg's Shapiro term below needs.
        double tau_d = g.rho / SPEED_OF_LIGHT;
        double tau_u = tau_d;
        double rhu_x = g.rho_x, rhu_y = g.rho_y, rhu_z = g.rho_z, rho_u = g.rho;
        double rtx_x = xe, rtx_y = ye, rtx_z = ze;
        double vtx_x, vtx_y, vtx_z;
        if (this_det.has_transmitter)
        {
            rtx_x = this_det.transmitter_position[0];
            rtx_y = this_det.transmitter_position[1];
            rtx_z = this_det.transmitter_position[2];
            rhu_x = rbx - rtx_x;
            rhu_y = rby - rtx_y;
            rhu_z = rbz - rtx_z;
            rho_u = sqrt(rhu_x * rhu_x + rhu_y * rhu_y + rhu_z * rhu_z);
            tau_u = rho_u / SPEED_OF_LIGHT;
            vtx_x = this_det.transmitter_velocity[0];
            vtx_y = this_det.transmitter_velocity[1];
            vtx_z = this_det.transmitter_velocity[2];
        }
        else
        {
            for (int it = 0; it < 3; it++)
            {
                double tau = tau_d + tau_u;
                // x(t - tau) = x - v tau + a tau^2 / 2. The acceleration term
                // is + (it was -, which put the station 0.3-1.9 km off for
                // Goldstone and Arecibo and shifted delays by a tau^2 / c, 1-7 us).
                rtx_x = xe - vox * tau + 0.5 * aox * tau * tau;
                rtx_y = ye - voy * tau + 0.5 * aoy * tau * tau;
                rtx_z = ze - voz * tau + 0.5 * aoz * tau * tau;
                rhu_x = rbx - rtx_x;
                rhu_y = rby - rtx_y;
                rhu_z = rbz - rtx_z;
                rho_u = sqrt(rhu_x * rhu_x + rhu_y * rhu_y + rhu_z * rhu_z);
                tau_u = rho_u / SPEED_OF_LIGHT;
            }
            const double tau = tau_d + tau_u;
            vtx_x = vox - aox * tau; // station velocity at transmit
            vtx_y = voy - aoy * tau;
            vtx_z = voz - aoz * tau;
        }
        rhu_x /= rho_u; // up-leg unit vector (bounce -> transmit station)
        rhu_y /= rho_u;
        rhu_z /= rho_u;

        double model_delay = tau_d + tau_u; // round-trip light time (days)

        // Shapiro (relativistic) delay. The signal traverses the Sun's potential
        // on each leg; for a leg between A and B,
        //     dt = (2 GM / c^3) ln[(r_A + r_B + rho) / (r_A + r_B - rho)]
        // with r_A and r_B heliocentric distances and rho the leg length. At the
        // geometries these observations are made it is a few microseconds --
        // small, but radar uncertainties here are 0.3 to 2 us, so leaving it out
        // biases the delay by several sigma per observation and inflates the
        // chi-square enough to reject an otherwise good fit.
        //
        // The Sun is evaluated once, at the receive epoch. It moves of order
        // 1e-5 au during a round trip, which shifts the logarithm's argument far
        // below the microsecond level.
        // The ephemeris is passed in rather than taken from r->extras: the
        // simulation used for residuals has no assist_extras attached, so that
        // pointer is NULL here.
        if (ephem != NULL)
        {
            struct reb_particle sun = assist_get_particle(ephem, ASSIST_BODY_SUN, r->t);
            auto heliocentric_distance = [&](double x, double y, double z) {
                double dx = x - sun.x, dy = y - sun.y, dz = z - sun.z;
                return sqrt(dx * dx + dy * dy + dz * dz);
            };
            double r_bounce = heliocentric_distance(rbx, rby, rbz);
            double r_receive = heliocentric_distance(xe, ye, ze);
            double r_transmit = heliocentric_distance(rtx_x, rtx_y, rtx_z);
            const double two_gm_over_c3 =
                2.0 * GM_SUN_AU3_D2 / (SPEED_OF_LIGHT * SPEED_OF_LIGHT * SPEED_OF_LIGHT);
            double up = (r_transmit + r_bounce + rho_u) / (r_transmit + r_bounce - rho_u);
            double down = (r_bounce + r_receive + g.rho) / (r_bounce + r_receive - g.rho);
            // Guard the logarithms: the denominators vanish only for a signal
            // grazing the Sun, which is not an observable geometry, but a
            // non-positive argument must never reach log().
            if (up > 0.0 && down > 0.0)
                model_delay += two_gm_over_c3 * (log(up) + log(down));
        }
        // Round-trip range rate. The observable is c * d(tau)/d(t_receive), and
        // differentiating the two implicit light-time equations leaves a
        // retardation denominator on each leg:
        //
        //   dt_bounce   / dt_receive = (c + rho_down . v_receiver)
        //                            / (c + rho_down . v_asteroid)
        //   dt_transmit / dt_receive = dt_bounce/dt_receive
        //                            * (c - rho_up . v_asteroid)
        //                            / (c - rho_up . v_transmitter)
        //   range rate               = c * (1 - dt_transmit/dt_receive)
        //
        // To first order this is the instantaneous sum of the two one-way range
        // rates, which is what this model used to compute. The omitted term is a
        // fractional error of order rho.v/c: small, but on (6489) Golevka's 1995
        // apparition the line-of-sight rate reaches 6 km/s, making it 5 to 7 Hz
        // against stated uncertainties of 0.09 to 0.40 Hz. The same denominator
        // is already applied to the range partials below, as ltdenom.
        double rd_v_ast = g.rho_x * vax + g.rho_y * vay + g.rho_z * vaz;
        double rd_v_rcv = g.rho_x * vox + g.rho_y * voy + g.rho_z * voz;
        double ru_v_ast = rhu_x * vax + rhu_y * vay + rhu_z * vaz;
        double ru_v_tx = rhu_x * vtx_x + rhu_y * vtx_y + rhu_z * vtx_z;
        double dt_bounce = (SPEED_OF_LIGHT + rd_v_rcv) / (SPEED_OF_LIGHT + rd_v_ast);
        double dt_transmit =
            dt_bounce * (SPEED_OF_LIGHT - ru_v_ast) / (SPEED_OF_LIGHT - ru_v_tx);
        double model_doppler = SPEED_OF_LIGHT * (1.0 - dt_transmit);
        resid.delay_resid = rd.delay - model_delay;
        resid.doppler_resid = rd.doppler - model_doppler;

        // Partials use the single-leg-times-two Jacobian: the up and down legs are
        // parallel to ~|Earth displacement|/rho ~ 2e-4 rad, so the two-leg residual
        // and this Jacobian agree to that level. Gauss-Newton converges on the
        // (data-driven, two-leg) residual regardless; the Jacobian only sets the
        // step direction (cf. the streak treatment). Loops over npar so non-grav
        // (A1/A2/A3) variational partials, when active, are produced for radar too.
        for (int i = 0; i < npar; i++)
        {
            size_t vn = var + i;
            // Exact single-leg range partial (light-time corrected):
            //   d rho / d param = ddist / (1 + (rho_hat . v_ast)/c).
            double range_partial = g.ddist[i] / ltdenom;
            // d(model_delay)/d param ~ (2/c) d rho / d param.
            parts.delay_partials.push_back(-2.0 * range_partial / SPEED_OF_LIGHT);

            // d(model_doppler)/d param = 2 d(rho_hat . v_rel)/d param.
            // Total position partial incl. the light-time shift of the emission
            // time (t_ret = t_obs - rho/c => d t_ret = -range_partial/c).
            double drk_x = g.dxk[i] - vax * range_partial / SPEED_OF_LIGHT;
            double drk_y = g.dyk[i] - vay * range_partial / SPEED_OF_LIGHT;
            double drk_z = g.dzk[i] - vaz * range_partial / SPEED_OF_LIGHT;
            // Velocity variational partials (the a_ast * d t_ret term is ~1e-4
            // smaller and omitted, matching the streak treatment).
            double dvk_x = r->particles[vn].vx;
            double dvk_y = r->particles[vn].vy;
            double dvk_z = r->particles[vn].vz;

            // d(rho_hat)/d param = (I - rho_hat rho_hat^T)/rho . drk, so
            //   dq = rho_hat . dvk + (v_rel . drk - q (rho_hat . drk))/rho.
            double rdotdrk = g.rho_x * drk_x + g.rho_y * drk_y + g.rho_z * drk_z;
            double dq = (g.rho_x * dvk_x + g.rho_y * dvk_y + g.rho_z * dvk_z) +
                        ((vrx * drk_x + vry * drk_y + vrz * drk_z) - q * rdotdrk) * g.invd;
            parts.doppler_partials.push_back(-2.0 * dq);
        }

        int nrows = (rd.has_delay ? 1 : 0) + (rd.has_doppler ? 1 : 0);
        resid.n_resid = parts.n_resid = nrows;
        resid.obs_kind = parts.obs_kind = ObsKind::Radar;
        resid.has_delay = parts.has_delay = rd.has_delay;
        resid.has_doppler = parts.has_doppler = rd.has_doppler;
    }

    // ---- Optical astrometry residuals + partials ----
    void compute_optical_residuals(struct reb_simulation *r, const Observation &this_det,
                                   int var, int npar, const ResidualGeometry &g,
                                   residuals &resid, partials &parts)
    {
        Eigen::Vector3d Av = this_det.a_vec;
        Eigen::Vector3d Dv = this_det.d_vec;

        double Ax = Av.x(), Ay = Av.y(), Az = Av.z();
        double Dx = Dv.x(), Dy = Dv.y(), Dz = Dv.z();

        resid.x_resid = -(g.rho_x * Ax + g.rho_y * Ay + g.rho_z * Az);
        resid.y_resid = -(g.rho_x * Dx + g.rho_y * Dy + g.rho_z * Dz);

        // dxk/dyk/dzk, ddist and invd come from the shared geometry; size for the
        // max param count (6 state + up to 3 non-grav) and loop npar.
        double drho_x[9], drho_y[9], drho_z[9];
        double dx_resid[9];
        double dy_resid[9];
        for (int i = 0; i < npar; i++)
        {
            drho_x[i] = g.dxk[i] * g.invd - g.rho_x * g.invd * g.ddist[i] - r->particles[0].vx * g.ddist[i] * g.invd / SPEED_OF_LIGHT;
            drho_y[i] = g.dyk[i] * g.invd - g.rho_y * g.invd * g.ddist[i] - r->particles[0].vy * g.ddist[i] * g.invd / SPEED_OF_LIGHT;
            drho_z[i] = g.dzk[i] * g.invd - g.rho_z * g.invd * g.ddist[i] - r->particles[0].vz * g.ddist[i] * g.invd / SPEED_OF_LIGHT;

            dx_resid[i] = -(drho_x[i] * Ax + drho_y[i] * Ay + drho_z[i] * Az);
            dy_resid[i] = -(drho_x[i] * Dx + drho_y[i] * Dy + drho_z[i] * Dz);
        }

        for (int i = 0; i < npar; i++)
        {
            parts.x_partials.push_back(dx_resid[i]);
        }
        for (int i = 0; i < npar; i++)
        {
            parts.y_partials.push_back(dy_resid[i]);
        }
    }

    // ---- Streak (sky-motion-rate) residuals + partials ----
    // Only StreakObservations contribute the two extra rate rows (on top of the
    // optical ra/dec rows). The forward model matches Sorcha's RARateCosDec/
    // DecRate (great-circle, cos(Dec) included), including the (1 - d(delta_t)/dt)
    // light-time-rate factor; the partials use the geometric rate Jacobian (the
    // omitted LT factor perturbs them by ~1e-4, negligible for LM). See orbitfit.py
    // for the observed-rate unit/convention contract.
    void compute_streak_residuals(struct reb_simulation *r, const Observation &this_det,
                                  int var, int npar, const ResidualGeometry &g,
                                  residuals &resid, partials &parts)
    {
        const StreakObservation &sk = std::get<StreakObservation>(this_det.observation_type);

        Eigen::Vector3d Av = this_det.a_vec;
        Eigen::Vector3d Dv = this_det.d_vec;
        double Ax = Av.x(), Ay = Av.y(), Az = Av.z();
        double Dx = Dv.x(), Dy = Dv.y(), Dz = Dv.z();

        // Emission-time asteroid velocity (integrate_light_time left the sim at
        // the retarded time) and the observer velocity.
        double vax = r->particles[0].vx, vay = r->particles[0].vy, vaz = r->particles[0].vz;
        double vox = this_det.observer_velocity[0];
        double voy = this_det.observer_velocity[1];
        double voz = this_det.observer_velocity[2];
        double vrx = vax - vox, vry = vay - voy, vrz = vaz - voz; // v_rel

        double q = g.rho_x * vrx + g.rho_y * vry + g.rho_z * vrz; // rho_hat . v_rel = range rate
        double ddeltatdt = q / SPEED_OF_LIGHT;

        // d(rho_hat)/dt with Sorcha's light-time-rate factor.
        double drx = vax * (1.0 - ddeltatdt) - vox;
        double dry = vay * (1.0 - ddeltatdt) - voy;
        double drz = vaz * (1.0 - ddeltatdt) - voz;
        double wx = (drx - q * g.rho_x) * g.invd;
        double wy = (dry - q * g.rho_y) * g.invd;
        double wz = (drz - q * g.rho_z) * g.invd;

        double model_ra_rate = Ax * wx + Ay * wy + Az * wz;
        double model_dec_rate = Dx * wx + Dy * wy + Dz * wz;
        resid.ra_rate_resid = sk.ra_rate - model_ra_rate;
        resid.dec_rate_resid = sk.dec_rate - model_dec_rate;

        // Geometry Jacobians (observed basis A/D held fixed):
        //   p = X.rho_hat, s = X.v_rel, q = rho_hat.v_rel
        //   dR/dr = -(q X + p v_rel + (s - 3 p q) rho_hat)/dist^2
        //   dR/dv = (X - p rho_hat)/dist
        double pA = Ax * g.rho_x + Ay * g.rho_y + Az * g.rho_z;
        double sA = Ax * vrx + Ay * vry + Az * vrz;
        double pD = Dx * g.rho_x + Dy * g.rho_y + Dz * g.rho_z;
        double sD = Dx * vrx + Dy * vry + Dz * vrz;
        double invd2 = g.invd * g.invd;

        double dRdrA[3] = {-(q * Ax + pA * vrx + (sA - 3 * pA * q) * g.rho_x) * invd2,
                           -(q * Ay + pA * vry + (sA - 3 * pA * q) * g.rho_y) * invd2,
                           -(q * Az + pA * vrz + (sA - 3 * pA * q) * g.rho_z) * invd2};
        double dRdvA[3] = {(Ax - pA * g.rho_x) * g.invd, (Ay - pA * g.rho_y) * g.invd, (Az - pA * g.rho_z) * g.invd};
        double dRdrD[3] = {-(q * Dx + pD * vrx + (sD - 3 * pD * q) * g.rho_x) * invd2,
                           -(q * Dy + pD * vry + (sD - 3 * pD * q) * g.rho_y) * invd2,
                           -(q * Dz + pD * vrz + (sD - 3 * pD * q) * g.rho_z) * invd2};
        double dRdvD[3] = {(Dx - pD * g.rho_x) * g.invd, (Dy - pD * g.rho_y) * g.invd, (Dz - pD * g.rho_z) * g.invd};

        for (int i = 0; i < npar; i++)
        {
            size_t vn = var + i;
            // d r_obj/d param_i: variational position + light-time shift of the
            // emission time (v_ast * d t_ret, t_ret = t_obs - rho/c).
            double ltf = g.ddist[i] / SPEED_OF_LIGHT;
            double drk_x = g.dxk[i] - vax * ltf;
            double drk_y = g.dyk[i] - vay * ltf;
            double drk_z = g.dzk[i] - vaz * ltf;
            // d v_obj/d param_i: velocity variational partials (the a_ast * d t_ret
            // light-time term is ~1e-4 smaller and omitted).
            double dvk_x = r->particles[vn].vx;
            double dvk_y = r->particles[vn].vy;
            double dvk_z = r->particles[vn].vz;

            double dmodel_ra = dRdrA[0] * drk_x + dRdrA[1] * drk_y + dRdrA[2] * drk_z +
                               dRdvA[0] * dvk_x + dRdvA[1] * dvk_y + dRdvA[2] * dvk_z;
            double dmodel_dec = dRdrD[0] * drk_x + dRdrD[1] * drk_y + dRdrD[2] * drk_z +
                                dRdvD[0] * dvk_x + dRdvD[1] * dvk_y + dRdvD[2] * dvk_z;

            // residual = observed - model, so partial = -d(model)/d param.
            parts.ra_rate_partials.push_back(-dmodel_ra);
            parts.dec_rate_partials.push_back(-dmodel_dec);
        }

        resid.n_resid = 4;
        parts.n_resid = 4;
    }

    void compute_single_residuals(struct assist_ephem *ephem,
                                  struct assist_extras *ax,
                                  int var,
                                  Observation this_det,
                                  residuals &resid,
                                  partials &parts,
                                  int npar = 6)
    {
        // npar is the number of fitted parameters: 6 (state) or 6+N when fitting
        // non-gravitational parameters. The extra variational particles for those
        // params are contiguous after the 6 state ones (var+6, var+7, ...; see
        // add_variational_particles / issue #351), so every partial loop below
        // simply runs to npar and reads var+i uniformly -- ASSIST drives the param
        // particles via particle_params while the state ones use their seeds.

        // Takes a detection/observation and
        // a simulation as arguments.
        // Returns the model observation, the
        // residuals, and the partial derivatives.

        struct reb_simulation *r = ax->sim;

        double jd_tdb = this_det.epoch;

        double xe = this_det.observer_position[0];
        double ye = this_det.observer_position[1];
        double ze = this_det.observer_position[2];

        // 5. compare the model result to the observation.
        //   This means dotting the model unit vector with the
        //   A and D vectors of the observation

        reb_vec3d r_obs = {xe, ye, ze};
        double t_obs = jd_tdb - ephem->jd_ref;

        int j = 0;
        // Iterate the (up-)leg light time: leaves the sim at the retarded
        // emission/bounce time with the asteroid position AND velocity.
        integrate_light_time(ax, j, t_obs, r_obs, 0.0, 4, SPEED_OF_LIGHT);

        // Topocentric range vector and distance; then normalise to the unit
        // line-of-sight rho_hat (rho keeps the distance).
        double rho_x = r->particles[j].x - xe;
        double rho_y = r->particles[j].y - ye;
        double rho_z = r->particles[j].z - ze;
        double rho = sqrt(rho_x * rho_x + rho_y * rho_y + rho_z * rho_z);

        rho_x /= rho;
        rho_y /= rho;
        rho_z /= rho;
        double invd = 1. / rho;

        // Shared geometry for all three observable paths (rho_hat, the
        // topocentric distance, and the per-parameter variational partials).
        ResidualGeometry g;
        g.rho_x = rho_x;
        g.rho_y = rho_y;
        g.rho_z = rho_z;
        g.rho = rho;
        g.invd = invd;
        for (int i = 0; i < npar; i++)
        {
            size_t vn = var + i;
            g.dxk[i] = r->particles[vn].x;
            g.dyk[i] = r->particles[vn].y;
            g.dzk[i] = r->particles[vn].z;
            g.ddist[i] = g.rho_x * g.dxk[i] + g.rho_y * g.dyk[i] + g.rho_z * g.dzk[i];
        }

        // Dispatch by observation type. Radar is standalone; optical always runs
        // for non-radar, and a streak adds its two rate rows on top.
        if (std::holds_alternative<RadarObservation>(this_det.observation_type))
        {
            compute_radar_residuals(ephem, r, this_det, var, npar, g, resid, parts);
            return;
        }
        compute_optical_residuals(r, this_det, var, npar, g, resid, parts);
        if (std::holds_alternative<StreakObservation>(this_det.observation_type))
        {
            compute_streak_residuals(r, this_det, var, npar, g, resid, parts);
        }
    }

    // Remap one detection's partial vector into a wider per-arc layout. The
    // residual functions build partials as [state(6), amp(nactive)]; the per-arc
    // (piecewise-constant non-grav) fit needs this pass's `nactive` amplitude
    // columns placed at `amp_col_offset` within a full-width `npar_total` row, so
    // the earlier arc's amplitudes and the later arc's occupy disjoint columns
    // (the other arc's columns stay zero for this detection). No-op when the
    // source already spans npar_total (the ordinary shared-amplitude fit).
    static void remap_amp_partials(std::vector<double> &v, int nactive,
                                   int amp_col_offset, int npar_total)
    {
        if (v.empty() || (int)v.size() == npar_total)
            return;
        std::vector<double> out(npar_total, 0.0);
        for (int i = 0; i < 6; i++)
            out[i] = v[i];
        for (int k = 0; k < nactive; k++)
            out[amp_col_offset + k] = v[6 + k];
        v.swap(out);
    }

    // This routine requires that resid_vec and partials_vec are
    // preallocated because the indices in out_seq will be used for
    // random access of locations in those vectors.
    // Also, in_seq and out_seq must be of the same length.
    //
    // Per-arc (piecewise-constant non-grav) fit: when npar_total > 0 the partials
    // are widened to npar_total columns and this pass's amplitude partials placed
    // at amp_col_offset (see remap_amp_partials). Defaults (npar_total = -1)
    // preserve the ordinary layout exactly.
    void compute_residuals_sequence(struct assist_ephem *ephem,
                                    struct reb_particle p0, double epoch,
                                    std::vector<Observation> &detections,
                                    std::vector<residuals> &resid_vec,
                                    std::vector<partials> &partials_vec,
                                    std::vector<size_t> &in_seq,
                                    std::vector<size_t> &out_seq,
                                    int nongrav_mask = 0, const double *a123 = nullptr,
                                    const double *gofr = nullptr,
                                    int amp_col_offset = 6, int npar_total = -1)
    {

        // Pass in this simulation stuff to keep it flexible
        struct reb_simulation *r = reb_simulation_create();
        apply_ias15_min_dt(r);
        struct assist_extras *ax = assist_attach(r, ephem);
        apply_ias15_adaptive_mode(r);  // after attach: ASSIST forces mode 1

        // 0. Set initial time, relative to ephem->jd_ref
        r->t = epoch - ephem->jd_ref;

        // 1. Add the main particle to the REBOUND simulation.
        reb_simulation_add(r, p0);

        // 2. incorporate the variational particles. When fitting non-grav params we
        //    add one extra (zero-seed) variational particle per active parameter
        //    for d(state)/dA_i. active[] holds the param indices (0=A1,1=A2,2=A3).
        std::vector<int> active;
        for (int i = 0; i < 3; i++)
            if (nongrav_mask & (1 << i))
                active.push_back(i);
        int nactive = (int)active.size();
        int npar = 6 + nactive;
        int var;
        add_variational_particles(r, 0, &var, nactive);

        // 2b. Non-gravitational setup (issue #351). Enable the Marsden non-grav
        //     force with the standard 1/r^2 g(r), set the asteroid's [A1,A2,A3], and
        //     point each parameter variational particle's direction (dA_i = 1) via
        //     particle_params. ASSIST then integrates d(state)/dA_i into that var
        //     particle. particle_params is laid out as 3*(N_real + N_var): the first
        //     triple is the real particle's [A1,A2,A3]; the triple for variational
        //     particle v is its [dA1,dA2,dA3]. NB: ASSIST skips the whole non-grav
        //     block (incl. its variational source) when A1=A2=A3=0, so the caller
        //     seeds the active params with a tiny nonzero value to keep their
        //     columns non-degenerate. The pp buffer must outlive the integrations.
        std::vector<double> pp;
        if (nactive > 0)
        {
            ax->forces = (enum ASSIST_FORCES)(ax->forces | ASSIST_FORCE_NON_GRAVITATIONAL);
            // g(r) = alpha*(r/r0)^-nm*(1+(r/r0)^nn)^-nk. Default (gofr==nullptr) is the
            // asteroidal inverse-square law (r/r0)^-2; a comet fit passes its Marsden
            // law as [alpha, nm, nn, nk, r0] (e.g. water-ice sublimation).
            if (gofr)
            {
                ax->alpha = gofr[0]; ax->nm = gofr[1]; ax->nn = gofr[2]; ax->nk = gofr[3]; ax->r0 = gofr[4];
            }
            else
            {
                ax->alpha = 1.0; ax->nm = 2.0; ax->nk = 0.0; ax->nn = 1.0; ax->r0 = 1.0;
            }
            int nreal = 1;
            int nvar = npar; // 6 state + nactive param particles
            pp.assign(3 * (nreal + nvar), 0.0);
            if (a123)
                for (int i = 0; i < 3; i++)
                    pp[i] = a123[i]; // real particle [A1,A2,A3]
            for (int k = 0; k < nactive; k++)
                // k-th param var particle (var particle index 6+k) tracks active[k]
                pp[3 * (nreal + 6 + k) + active[k]] = 1.0;
            ax->particle_params = pp.data();
        }

        // 3. iterate over a sequence of detections.
        for (size_t i = 0; i < in_seq.size(); ++i)
        {

            size_t j = in_seq[i];
            size_t k = out_seq[i];

            residuals resids;
            partials parts;
            Observation this_det = detections[j];
            compute_single_residuals(ephem, ax, var,
                                     this_det,
                                     resids,
                                     parts,
                                     npar);
            // Per-arc fit: widen this pass's partials into the shared layout so
            // the earlier/later arc amplitudes land in disjoint columns.
            if (npar_total > 0)
            {
                remap_amp_partials(parts.x_partials, nactive, amp_col_offset, npar_total);
                remap_amp_partials(parts.y_partials, nactive, amp_col_offset, npar_total);
                remap_amp_partials(parts.ra_rate_partials, nactive, amp_col_offset, npar_total);
                remap_amp_partials(parts.dec_rate_partials, nactive, amp_col_offset, npar_total);
                remap_amp_partials(parts.delay_partials, nactive, amp_col_offset, npar_total);
                remap_amp_partials(parts.doppler_partials, nactive, amp_col_offset, npar_total);
            }
            resid_vec[k] = resids;
            partials_vec[k] = parts;
        }

        assist_free(ax);
        reb_simulation_free(r);

        return;
    }

    void compute_residuals(struct assist_ephem *ephem,
                           struct reb_particle p0, double epoch,
                           std::vector<Observation> &detections,
                           std::vector<residuals> &resid_vec,
                           std::vector<partials> &partials_vec,
                           std::vector<size_t> &forward_in_seq,
                           std::vector<size_t> &forward_out_seq,
                           std::vector<size_t> &reverse_in_seq,
                           std::vector<size_t> &reverse_out_seq,
                           int nongrav_mask = 0, const double *a123 = nullptr,
                           const double *gofr = nullptr,
                           const double *a123_fwd = nullptr)
    {
        // Per-arc (piecewise-constant non-grav) switch: the presence of a123_fwd
        // means the forward march (later apparition, arc B) carries its own
        // amplitude triple in columns [6+nactive .. 6+2*nactive), while the
        // reverse march (earlier apparition, arc A) uses a123 in columns
        // [6 .. 6+nactive). The fit epoch must sit between the two apparitions so
        // forward=arc B and reverse=arc A. With a123_fwd null this is the ordinary
        // shared-amplitude fit (npar_total = -1 -> no remap, byte-identical).
        bool per_arc = (a123_fwd != nullptr);
        int nactive = 0;
        for (int i = 0; i < 3; i++)
            if (nongrav_mask & (1 << i))
                nactive++;
        int npar_total = per_arc ? 6 + 2 * nactive : -1;
        int off_fwd = per_arc ? 6 + nactive : 6;

        // Forward march = later arc (arc B).
        compute_residuals_sequence(ephem, p0, epoch,
                                   detections,
                                   resid_vec,
                                   partials_vec,
                                   forward_in_seq,
                                   forward_out_seq,
                                   nongrav_mask, per_arc ? a123_fwd : a123, gofr,
                                   off_fwd, npar_total);

        // Reverse march = earlier arc (arc A).
        compute_residuals_sequence(ephem, p0, epoch,
                                   detections,
                                   resid_vec,
                                   partials_vec,
                                   reverse_in_seq,
                                   reverse_out_seq,
                                   nongrav_mask, a123, gofr,
                                   6, npar_total);
    }

    // Forward declaration: create_sequences is defined later in this translation
    // unit (after compute_dX), but residuals_at_state below needs it.
    void create_sequences(std::vector<double> &times, double epoch,
                          std::vector<size_t> &reverse_in_seq, std::vector<size_t> &reverse_out_seq,
                          std::vector<size_t> &forward_in_seq, std::vector<size_t> &forward_out_seq);

    // Per-observation residuals + mapped covariance at a fixed state, computed
    // with the fit's own efficient forward+backward single-pass integration.
    // This is a fast replacement for predict_sequence in the outlier-rejection
    // loop: predict_sequence does N fresh integrations from the epoch (~10x the
    // cost of a whole fit), while this reuses create_sequences + compute_residuals
    // for one forward + one backward pass over the sorted arc.
    //
    // Returns, per detection (input order): [x_resid, y_resid, oc00, oc01, oc11,
    // n_resid], where (x_resid, y_resid) is the raw tangent-plane residual
    // (radians) and oc** is the 2x2 mapped state covariance B*cov*B^T (symmetric,
    // so oc10 == oc01). Astrometry/optical rows only; radar/streak rows fall back
    // to zero covariance (their partials layout differs).
    std::vector<std::array<double, 6>>
    residuals_at_state(struct assist_ephem *ephem,
                       FitResult fit,
                       std::vector<Observation> &detections,
                       Eigen::MatrixXd &cov)
    {
        struct reb_particle p0;
        p0.x = fit.state[0];
        p0.y = fit.state[1];
        p0.z = fit.state[2];
        p0.vx = fit.state[3];
        p0.vy = fit.state[4];
        p0.vz = fit.state[5];
        double epoch = fit.epoch;

        size_t N = detections.size();
        std::vector<residuals> resid_vec(N);
        std::vector<partials> partials_vec(N);

        std::vector<double> times(N);
        for (size_t i = 0; i < N; ++i)
            times[i] = detections[i].epoch;

        std::vector<size_t> forward_in_seq, forward_out_seq, reverse_in_seq, reverse_out_seq;
        create_sequences(times, epoch,
                         reverse_in_seq, reverse_out_seq,
                         forward_in_seq, forward_out_seq);

        // issue #522: pass the fitted non-gravitational parameters through, or the
        // residuals are those of a gravity-only trajectory started from a state
        // that was fitted WITH non-gravs -- which is not the fit's residual.
        // The fit's own g(r) law, which the amplitudes refer to.
        const double a123[3] = {fit.a1, fit.a2, fit.a3};
        compute_residuals(ephem, p0, epoch,
                          detections,
                          resid_vec, partials_vec,
                          forward_in_seq, forward_out_seq,
                          reverse_in_seq, reverse_out_seq,
                          fit.nongrav_mask,
                          fit.nongrav_mask ? a123 : nullptr,
                          fit.nongrav_mask ? fit.gofr.data() : nullptr);

        // Map the joint state + amplitude covariance when the fit carries it
        // (the partials then hold 6 + n columns), else the state block alone.
        const int n_param = nongrav_cov_params(fit);
        const int npar = 6 + n_param;
        const Eigen::MatrixXd Cj = joint_covariance(fit, cov, n_param);

        std::vector<std::array<double, 6>> out(N);
        for (size_t i = 0; i < N; ++i)
        {
            double oc00 = 0.0, oc01 = 0.0, oc11 = 0.0;
            // Optical astrometry: 2 rows, B is 2 x npar over the fitted parameters.
            if ((int)partials_vec[i].x_partials.size() >= npar &&
                (int)partials_vec[i].y_partials.size() >= npar)
            {
                Eigen::MatrixXd B(2, npar);
                for (int j = 0; j < npar; ++j)
                {
                    B(0, j) = partials_vec[i].x_partials[j];
                    B(1, j) = partials_vec[i].y_partials[j];
                }
                Eigen::Matrix2d oc = B * Cj * B.transpose();
                oc00 = oc(0, 0);
                oc01 = oc(0, 1);
                oc11 = oc(1, 1);
            }
            out[i] = {resid_vec[i].x_resid, resid_vec[i].y_resid,
                      oc00, oc01, oc11, static_cast<double>(resid_vec[i].n_resid)};
        }
        return out;
    }


    // Rank check and covariance from the undamped weighted Jacobian at the solution.
    //
    // A is [ sqrt(W) B ; L^T ] (the prior rows only in a #419 sequential update), so
    // A^T A is the normal matrix N. The covariance used to be N.inverse(). Forming N
    // squares the 2-norm condition number of A, and nothing tested the rank, so an
    // ill-posed fit (a single pair of positions, say) came back with a finite but
    // indefinite covariance and flag 0.
    //
    // Here the parameters are scaled first: each column of A is divided by its
    // 2-norm, so that au, au/day and au/day^2 columns are compared on the same
    // footing. A column-pivoting QR of the scaled matrix, A D^-1 P = Q R, then gives
    //   - the numerical rank: the number of |R_ii| above RANK_RTOL * |R_00|, and
    //   - the covariance  N^-1 = D^-1 P R^-1 R^-T P^T D^-1,
    // which is symmetric positive semi-definite by construction and never forms N.
    // The scaling matters for the rank decision and for the pivot order, which are
    // not invariant under a change of units; the Householder step solve is.
    //
    // RANK_RTOL = 1e-10 marks a scaled Jacobian whose condition number exceeds
    // 1e10, i.e. a scaled normal matrix past 1e20, beyond what double precision
    // resolves (1/eps = 4.5e15). Real fits sit far below it: about 2e3 for (152563)
    // 1992 BF with A2 fitted, and at most 2e6 for one-season arcs of distant TNOs.
    constexpr double RANK_RTOL = 1e-10;
    constexpr int FLAG_RANK_DEFICIENT = 11;  // matches layup.constants

    struct JacobianCovariance
    {
        Eigen::MatrixXd cov;   // npar x npar, in the original (unscaled) units
        int rank = 0;          // numerical rank of the scaled Jacobian
        double rcond = 0.0;    // min |R_ii| / max |R_ii|, an estimate of 1/cond(A D^-1)
        bool full_rank = false;
    };

    JacobianCovariance covariance_from_jacobian(const Eigen::MatrixXd &A)
    {
        const int n = (int)A.cols();
        JacobianCovariance out;
        out.cov = Eigen::MatrixXd::Constant(n, n, std::numeric_limits<double>::quiet_NaN());
        if (n == 0 || !A.allFinite())
            return out;

        // Column scales. A zero column keeps scale 1; it is caught by the rank test.
        Eigen::VectorXd d(n);
        for (int j = 0; j < n; j++)
        {
            const double cn = A.col(j).norm();
            d(j) = (cn > 0.0 && std::isfinite(cn)) ? cn : 1.0;
        }
        const Eigen::MatrixXd As = A * d.cwiseInverse().asDiagonal();

        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(As);
        const int k = std::min<int>((int)As.rows(), n);
        const Eigen::MatrixXd R = qr.matrixR().topLeftCorner(k, n).triangularView<Eigen::Upper>();
        const double r0 = k > 0 ? std::abs(R(0, 0)) : 0.0;
        int rank = 0;
        double rmin = HUGE_VAL;
        for (int i = 0; i < k; i++)
        {
            const double ri = std::abs(R(i, i));
            rmin = std::min(rmin, ri);
            if (r0 > 0.0 && ri > RANK_RTOL * r0)
                rank++;
        }
        out.rank = rank;
        out.rcond = (k == n && r0 > 0.0) ? rmin / r0 : 0.0;
        out.full_rank = (rank == n);
        if (k < n)
            return out;  // fewer rows than parameters: no covariance

        // N_s^-1 = P R^-1 R^-T P^T for the scaled problem, then undo the scaling.
        const Eigen::MatrixXd Rn = R.topLeftCorner(n, n);
        const Eigen::MatrixXd Rinv =
            Rn.triangularView<Eigen::Upper>().solve(Eigen::MatrixXd::Identity(n, n));
        const Eigen::MatrixXd Sp = Rinv * Rinv.transpose();
        const Eigen::MatrixXd P = qr.colsPermutation();
        Eigen::MatrixXd S = P * Sp * P.transpose();
        S = 0.5 * (S + S.transpose());
        const Eigen::VectorXd dinv = d.cwiseInverse();
        out.cov = dinv.asDiagonal() * S * dinv.asDiagonal();
        return out;
    }

    // The undamped weighted Jacobian [ sqrt(W) B ; L^T ] for covariance_from_jacobian.
    Eigen::MatrixXd weighted_jacobian(std::vector<residuals> &resid_vec,
                                      std::vector<partials> &partials_vec,
                                      const Eigen::SparseMatrix<double> &W,
                                      int npar,
                                      const Eigen::MatrixXd *prior_info);

    // Design matrix B (rows x npar) and residual vector, in the row order the
    // weight matrix uses: 2 rows per astrometric observation, 4 per streak,
    // and 1-2 per radar observation.
    void assemble_design(std::vector<residuals> &resid_vec,
                         std::vector<partials> &partials_vec,
                         int npar,
                         Eigen::MatrixXd &B,
                         Eigen::MatrixXd &resid_v)
    {
        const int mlength = (int)partials_vec.size();

        // Each observation contributes n_resid rows (2 for astrometry, 4 for a
        // streak: ra/dec position + ra/dec rate). Lay them out with a per-obs
        // prefix-sum offset; the weight matrix uses the identical ordering.
        std::vector<int> row_off(mlength);
        int total_rows = 0;
        for (int i = 0; i < mlength; i++)
        {
            row_off[i] = total_rows;
            total_rows += partials_vec[i].n_resid;
        }

        B.resize(total_rows, npar);
        resid_v.resize(total_rows, 1);
        for (size_t i = 0; i < partials_vec.size(); i++)
        {
            const int r0 = row_off[i];

            // Radar observations contribute a delay row and/or a Doppler row;
            // they have no astrometry rows, so handle them separately. Loop npar
            // so non-grav columns are filled when active.
            if (partials_vec[i].obs_kind == ObsKind::Radar)
            {
                int row = r0;
                if (partials_vec[i].has_delay)
                {
                    for (int j = 0; j < npar; j++)
                        B(row, j) = partials_vec[i].delay_partials[j];
                    resid_v(row) = resid_vec[i].delay_resid;
                    row++;
                }
                if (partials_vec[i].has_doppler)
                {
                    for (int j = 0; j < npar; j++)
                        B(row, j) = partials_vec[i].doppler_partials[j];
                    resid_v(row) = resid_vec[i].doppler_resid;
                    row++;
                }
                continue;
            }

            for (int j = 0; j < npar; j++)
            {
                B(r0, j) = partials_vec[i].x_partials[j];
                B(r0 + 1, j) = partials_vec[i].y_partials[j];
            }
            resid_v(r0) = resid_vec[i].x_resid;
            resid_v(r0 + 1) = resid_vec[i].y_resid;

            if (partials_vec[i].n_resid == 4)
            {
                for (int j = 0; j < npar; j++)
                {
                    B(r0 + 2, j) = partials_vec[i].ra_rate_partials[j];
                    B(r0 + 3, j) = partials_vec[i].dec_rate_partials[j];
                }
                resid_v(r0 + 2) = resid_vec[i].ra_rate_resid;
                resid_v(r0 + 3) = resid_vec[i].dec_rate_resid;
            }
        }

    }

    // Consider having this accept Eigen matrices as
    // input
    void compute_dX(std::vector<residuals> &resid_vec,
                    std::vector<partials> &partials_vec,
                    Eigen::SparseMatrix<double> W,
                    Eigen::MatrixXd &dX,
                    Eigen::MatrixXd &C,
                    Eigen::MatrixXd &chi2,
                    Eigen::MatrixXd &grad,
                    double lambda,
                    int npar = 6,
                    const Eigen::MatrixXd *prior_info = nullptr,
                    const Eigen::VectorXd *prior_dx = nullptr)
    {

        Eigen::MatrixXd B;
        Eigen::MatrixXd resid_v;
        assemble_design(resid_vec, partials_vec, npar, B, resid_v);
        const int total_rows = (int)B.rows();
        Eigen::MatrixXd eye = MatrixXd::Identity(npar, npar);

        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> Bt = B.transpose();
        // Undamped normal matrix. It is still wanted for the covariance and for
        // the non-grav conditioning check, but the Levenberg-Marquardt step below
        // is taken from the Jacobian directly rather than from C.
        C = Bt * W * B;

        grad = Bt * W * resid_v;

        // Gaussian prior / information-filter term (issue #419). For a sequential
        // update the prior N(x0, P0) summarising the previously-fit observations
        // contributes its information matrix Lambda0 = P0^-1 to the normal matrix
        // and Lambda0*(x - x0) to the gradient (x0 = prior mean, x = current
        // iterate). B and resid_v here are assembled over the NEW observations
        // only, so C = BtWB + Lambda0 is exactly the batch normal matrix of the
        // full (old summarised + new) problem, and its inverse (below, after the
        // LM damping is removed) is the posterior covariance. When prior_info is
        // null this reduces to the ordinary least-squares step.
        if (prior_info != nullptr)
        {
            C += *prior_info;
            grad += (*prior_info) * (*prior_dx);
        }

        // Take the damped step from the weighted Jacobian, not from the normal
        // matrix. Forming B^T W B squares the condition number, and for a joint
        // state + non-grav fit that is the difference between a solvable system
        // and an unsolvable one: on (6489) Golevka cond(sqrt(W) B) = 2.6e10
        // becomes cond(B^T W B) = 9.2e19, past what double precision resolves.
        // The solve then silently rank-truncates -- the three position components
        // of dX come back as exactly zero -- and the non-grav amplitude never
        // moves off its seed. Solving the equivalent damped least-squares problem
        //     min || [ sqrt(W) B ; sqrt(lambda) I ] dX - [ -sqrt(W) r ; 0 ] ||
        // by Householder QR gives the same step with the condition number
        // unsquared. W is diagonal, so sqrt(W) is elementwise.
        //
        // A #419 sequential update carries a Gaussian prior whose information
        // matrix Lambda0 = L L^T contributes L^T as further rows, with
        // -L^T (x - x0) as their right-hand side; the normal equations of the
        // augmented system are then exactly C + Lambda0 + lambda I and -grad.
        const int n_aug = npar + (prior_info != nullptr ? npar : 0);
        Eigen::MatrixXd A(total_rows + n_aug, npar);
        Eigen::VectorXd rhs(total_rows + n_aug);
        Eigen::VectorXd w_sqrt(total_rows);
        for (int i = 0; i < total_rows; i++)
            w_sqrt(i) = std::sqrt(W.coeff(i, i));
        A.topRows(total_rows) = w_sqrt.asDiagonal() * B;
        rhs.head(total_rows) = -(w_sqrt.asDiagonal() * resid_v);
        A.middleRows(total_rows, npar) = std::sqrt(lambda) * eye;
        rhs.segment(total_rows, npar).setZero();
        if (prior_info != nullptr)
        {
            Eigen::MatrixXd L = Eigen::LLT<Eigen::MatrixXd>(*prior_info).matrixL();
            A.bottomRows(npar) = L.transpose();
            rhs.tail(npar) = -(L.transpose() * (*prior_dx));
        }
        dX = A.householderQr().solve(rhs);

        chi2 = resid_v.transpose() * W * resid_v;
    }



    Eigen::MatrixXd weighted_jacobian(std::vector<residuals> &resid_vec,
                                      std::vector<partials> &partials_vec,
                                      const Eigen::SparseMatrix<double> &W,
                                      int npar,
                                      const Eigen::MatrixXd *prior_info)
    {
        Eigen::MatrixXd B, resid_v;
        assemble_design(resid_vec, partials_vec, npar, B, resid_v);
        const int total_rows = (int)B.rows();
        const int n_prior = (prior_info != nullptr) ? npar : 0;
        Eigen::MatrixXd A(total_rows + n_prior, npar);
        for (int i = 0; i < total_rows; i++)
            A.row(i) = std::sqrt(W.coeff(i, i)) * B.row(i);
        if (prior_info != nullptr)
        {
            Eigen::MatrixXd L = Eigen::LLT<Eigen::MatrixXd>(*prior_info).matrixL();
            A.bottomRows(npar) = L.transpose();
        }
        return A;
    }

    // Issue #477: the convergence test below compares each parameter step against the SAME
    // absolute `eps`, so it is not invariant under reparameterisation and it demands more
    // significant figures of a large parameter than of a small one. `frac` switches on the scaled
    // test the issue asks for: accept when the step is small compared with what the data can
    // determine, sigma_i = sqrt((N^-1)_ii).
    //
    // `eps` stays an absolute FLOOR, so a well-determined parameter is never held to a LOOSER bar
    // than today, and frac = 0 (the default) reproduces the present predicate exactly.
    //
    // `N` is the NORMAL MATRIX (B^T W B), not the covariance -- the variable is called `C` at the
    // call site, which is a trap: the formal variance is (N^-1)_ii, so using N_ii directly would
    // TIGHTEN the tolerance as the data improve, i.e. exactly backwards.
    // Second convergence test: the decrease in chi-square that the
    // undamped (Gauss-Newton) step g^T N^-1 g predicts at an accepted state. Below this the
    // fit is at its minimum for any statistical purpose (a step of ~1e-3 sigma), while the
    // absolute step test above can sit at the noise floor of the residuals: a 42 au object
    // fit in BK coordinates stalls with Gauss-Newton steps of 4e-11, far above eps = 1e-12,
    // at a chi-square already fixed to ten digits.
    constexpr double CHI2_GAIN_TOL = 1e-6;

    // Stall exit. At the noise floor of the integration and the partials, a fit
    // can sit at its minimum while the undamped step there still predicts a
    // decrease of a few times CHI2_GAIN_TOL that no trial can realise: every trial
    // is rejected, lambda grows, and the loop used to run to iter_max and report
    // a failure for a fit that had in fact converged (measured on the catalogue:
    // chi-square equal to 3e-7, the state within 1e-8 au). After STALL_REJECTIONS
    // consecutive rejections at one accepted state, that state is reported as
    // converged when the decrease the undamped step predicts is below
    // CHI2_STALL_TOL, a step of about 0.03 sigma. The same bound applies to a fit
    // that reaches iter_max. A larger predicted decrease still ends in failure.
    constexpr double CHI2_STALL_TOL = 1e-3;
    constexpr int STALL_REJECTIONS = 6;

    // How the LM loop ended, reported in FitResult.exit_reason.
    enum LMExit
    {
        LM_EXIT_UNKNOWN = 0,
        LM_EXIT_STEP = 1,           // undamped step below the step tolerance
        LM_EXIT_GAIN = 2,           // g^T N^-1 g below CHI2_GAIN_TOL
        LM_EXIT_STALL = 3,          // STALL_REJECTIONS rejections, g^T N^-1 g below CHI2_STALL_TOL
        LM_EXIT_ITERMAX_AT_MIN = 4, // iter_max reached, g^T N^-1 g below CHI2_STALL_TOL
        LM_EXIT_ITERMAX = 5,        // iter_max reached: not converged
        LM_EXIT_SEED_NAN = 6,       // the seed could not be evaluated
    };
    // Exit record of the most recent LM loop on this thread, copied into the
    // FitResult by the caller (the loop's own signature carries only the flag).
    struct LMExitRecord
    {
        int reason = LM_EXIT_UNKNOWN;
        double gain_gn = -1.0;
        int n_rej = 0;
    };
    static thread_local LMExitRecord g_lm_exit;

    int converged(const Eigen::MatrixXd &dX, double eps, double chi2,
                  const Eigen::MatrixXd *N = nullptr, double frac = 0.0)
    {
        // A NaN chi-square or step means the fit has diverged, not converged.
        // Without this guard the loop below reports convergence on a NaN step,
        // because abs(NaN) > eps is false for every element, so the function
        // falls through to "return 1" -- making orbit_fit report flag = 0
        // (success) for a NaN solution.
        // (The reduced-chi-square quality check lives after the LM loop, where
        // chi2_final/ndof > thresh sets flag = 2; see issue #367.)
        if (std::isnan(chi2))
        {
            return 0;
        }
        Eigen::VectorXd sigma;   // formal 1-sigma per parameter; empty when the scaled test is off
        if (N != nullptr && frac > 0.0 && N->rows() == dX.size() && N->rows() == N->cols())
        {
            Eigen::MatrixXd cov =
                N->ldlt().solve(Eigen::MatrixXd::Identity(N->rows(), N->cols()));
            sigma = cov.diagonal().cwiseMax(0.0).cwiseSqrt();
        }
        for (size_t i = 0; i < dX.size(); i++)
        {
            if (std::isnan(dX(i)))
            {
                return 0;
            }
            // An unusable covariance (singular, non-finite) falls back to `eps` rather than
            // refusing to converge.
            double tol = eps;
            if (sigma.size() > (Eigen::Index)i && std::isfinite(sigma((Eigen::Index)i)) &&
                sigma((Eigen::Index)i) > 0.0)
            {
                tol = std::max(eps, frac * sigma((Eigen::Index)i));
            }
            if (abs(dX(i)) > tol)
            {
                return 0;
            }
        }
        return 1;
    }

    typedef Eigen::Triplet<double> T;

    // Number of residual rows a single observation contributes: 2 (astrometry),
    // 4 (streak: ra/dec position + ra/dec rate), or 1-2 (radar: delay and/or
    // Doppler). Centralised so the layout, weight matrix, and dof count agree.
    size_t observation_residual_rows(const Observation &d)
    {
        if (std::holds_alternative<RadarObservation>(d.observation_type))
        {
            const auto &rd = std::get<RadarObservation>(d.observation_type);
            return (rd.has_delay ? 1 : 0) + (rd.has_doppler ? 1 : 0);
        }
        return std::holds_alternative<StreakObservation>(d.observation_type) ? 4 : 2;
    }

    // Total number of residual rows across all observations. Used for both the
    // normal-equation layout and the degrees-of-freedom count.
    size_t total_residual_rows(const std::vector<Observation> &detections)
    {
        size_t n = 0;
        for (const auto &d : detections)
            n += observation_residual_rows(d);
        return n;
    }

    Eigen::SparseMatrix<double> get_weight_matrix(std::vector<Observation> &detections)
    {
        const int mlength = (int)detections.size();

        // Match compute_dX's row layout: 2 (astrometry), 4 (streak), or 1-2 (radar).
        std::vector<int> row_off(mlength);
        int total_rows = 0;
        for (int i = 0; i < mlength; i++)
        {
            row_off[i] = total_rows;
            total_rows += (int)observation_residual_rows(detections[i]);
        }

        std::vector<T> tripletList;
        tripletList.reserve(total_rows);
        Eigen::SparseMatrix<double> W(total_rows, total_rows);

        for (size_t i = 0; i < mlength; i++)
        {
            const int r0 = row_off[i];

            // Radar: diagonal weights for the delay and/or Doppler rows, in the
            // same order compute_dX lays them out (delay first, then Doppler).
            if (std::holds_alternative<RadarObservation>(detections[i].observation_type))
            {
                const auto &rd = std::get<RadarObservation>(detections[i].observation_type);
                int row = r0;
                if (rd.has_delay)
                {
                    double d_unc = detections[i].delay_unc ? *detections[i].delay_unc : 1.0;
                    tripletList.push_back(T(row, row, 1.0 / (d_unc * d_unc)));
                    row++;
                }
                if (rd.has_doppler)
                {
                    double v_unc = detections[i].doppler_unc ? *detections[i].doppler_unc : 1.0;
                    tripletList.push_back(T(row, row, 1.0 / (v_unc * v_unc)));
                    row++;
                }
                continue;
            }

            double x_unc = *detections[i].ra_unc;
            tripletList.push_back(T(r0, r0, 1.0 / (x_unc * x_unc)));
            double y_unc = *detections[i].dec_unc;
            tripletList.push_back(T(r0 + 1, r0 + 1, 1.0 / (y_unc * y_unc)));

            if (std::holds_alternative<StreakObservation>(detections[i].observation_type))
            {
                double rar_unc = detections[i].ra_rate_unc ? *detections[i].ra_rate_unc : (24.0 / ARCSEC_PER_RAD);
                double der_unc = detections[i].dec_rate_unc ? *detections[i].dec_rate_unc : (24.0 / ARCSEC_PER_RAD);
                tripletList.push_back(T(r0 + 2, r0 + 2, 1.0 / (rar_unc * rar_unc)));
                tripletList.push_back(T(r0 + 3, r0 + 3, 1.0 / (der_unc * der_unc)));
            }
        }
        W.setFromTriplets(tripletList.begin(), tripletList.end());

        return W;
    }

    void create_sequences(std::vector<double> &times,
                          double epoch,
                          std::vector<size_t> &reverse_in_seq,
                          std::vector<size_t> &reverse_out_seq,
                          std::vector<size_t> &forward_in_seq,
                          std::vector<size_t> &forward_out_seq)
    {

        for (size_t i = 0; i < times.size(); i++)
        {
            if (times[i] > epoch)
            {
                forward_in_seq.push_back(i);
                forward_out_seq.push_back(i);
            }
            else
            {
                reverse_in_seq.push_back(i);
                reverse_out_seq.push_back(i);
            }
        }

        std::reverse(reverse_in_seq.begin(), reverse_in_seq.end());
        std::reverse(reverse_out_seq.begin(), reverse_out_seq.end());
    }

    int orbit_fit(struct assist_ephem *ephem,
                  struct reb_particle &p0,
                  double epoch,                            // Result from gauss
                  std::vector<Observation> &detections, // In Observation
                  std::vector<residuals> &resid_vec,    // Compute as part of run
                  std::vector<partials> &partials_vec,    // Compute as part of run
                  size_t &iters,                        // runtime
                  double &chi2_final,                    // result
                  Eigen::MatrixXd &cov,
                  double eps, // constant
                  size_t iter_max,
                  int nongrav_mask = 0,    // bitmask of non-grav params to fit (1=A1,2=A2,4=A3)
                  double *a123io = nullptr, // [A1,A2,A3] seed in / fitted out (3 doubles)
                  const Eigen::MatrixXd *prior_info = nullptr, // #419 sequential update:
                                                              // prior information matrix
                                                              // Lambda0 = P0^-1 (npar x npar),
                                                              // or null for ordinary LSQ
                  const double *gofr = nullptr, // [alpha,nm,nn,nk,r0] Marsden g(r); null -> r^-2
                  bool per_arc = false,     // piecewise-constant per-arc non-grav amplitudes
                  double *a123_fwd_io = nullptr, // arc-B [A1,A2,A3] seed in/out (per_arc)
                  double conv_frac = 0.0)   // #477 scaled convergence; 0 = today's absolute test
    { // runtime

        // Number of fitted parameters: 6 (state) + one per active non-grav param.
        // active[] holds the param indices (0=A1,1=A2,2=A3) in column order. ASSIST
        // skips the non-grav block when A1=A2=A3=0, which would zero the param
        // columns; seed each active param with a tiny nonzero value so its column
        // is non-degenerate. The partial does not depend on the seed's magnitude,
        // so the seed only has to be small enough to be dynamically irrelevant.
        // It was 1e-15 au/day^2, which is not: real Yarkovsky amplitudes are of
        // that order, so on a long arc with precise data the placeholder is a
        // sizeable fraction of the signal. On (6489) Golevka it is 6% of the true
        // A2 and raises the starting chi-square from 12,888 to 138,416 before the
        // first iteration. 1e-20 restores the gravity-only chi-square exactly.
        std::vector<int> active;
        for (int i = 0; i < 3; i++)
            if (nongrav_mask & (1 << i))
                active.push_back(i);
        int nactive = (int)active.size();
        // Per-arc (piecewise-constant non-grav) fit doubles the amplitude block:
        // 6 shared state + nactive arc-A amplitudes (cols 6..) + nactive arc-B
        // amplitudes (cols 6+nactive..). a123 holds arc A (earlier), a123b arc B
        // (later). Off, a123b is unused and the layout is the ordinary 6+nactive.
        int npar = per_arc ? 6 + 2 * nactive : 6 + nactive;
        double a123[3] = {0.0, 0.0, 0.0};
        double a123b[3] = {0.0, 0.0, 0.0};
        if (a123io)
            for (int i = 0; i < 3; i++)
                a123[i] = a123io[i];
        if (per_arc)
        {
            // Seed arc B from its own input if given, else from arc A.
            for (int i = 0; i < 3; i++)
                a123b[i] = (a123_fwd_io != nullptr) ? a123_fwd_io[i] : a123[i];
        }
        for (int k = 0; k < nactive; k++)
        {
            if (a123[active[k]] == 0.0)
                a123[active[k]] = NONGRAV_SEED_PLACEHOLDER;
            if (per_arc && a123b[active[k]] == 0.0)
                a123b[active[k]] = NONGRAV_SEED_PLACEHOLDER;
        }

        // #419 sequential update: snapshot the prior mean x0 (= the seed state)
        // so each iteration can form the offset (x - x0) that the prior gradient
        // term Lambda0*(x - x0) needs. Only used when prior_info is supplied.
        Eigen::VectorXd x0;
        if (prior_info != nullptr)
        {
            x0.resize(npar);
            x0(0) = p0.x;
            x0(1) = p0.y;
            x0(2) = p0.z;
            x0(3) = p0.vx;
            x0(4) = p0.vy;
            x0(5) = p0.vz;
            for (int k = 0; k < nactive; k++)
                x0(6 + k) = a123[active[k]];
        }

        std::vector<size_t> reverse_in_seq;
        std::vector<size_t> reverse_out_seq;

        std::vector<size_t> forward_in_seq;
        std::vector<size_t> forward_out_seq;

        std::vector<double> times(detections.size());

        for (int i = 0; i < detections.size(); i++)
        {
            times[i] = detections[i].epoch;
        }

        create_sequences(times, epoch,
                         reverse_in_seq, reverse_out_seq,
                         forward_in_seq, forward_out_seq);

        Eigen::SparseMatrix<double> W = get_weight_matrix(detections);

        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> C;
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> chi2;
        Eigen::MatrixXd dX;

        int flag = 1;

        // Levenberg-Marquardt with a correct gain ratio and true rejection.
        //
        // The loop used to compute the residuals at the current state and compare
        // that chi-square with the one before the last accepted step. So the gain
        // ratio set the actual reduction of the PREVIOUS step against the predicted
        // reduction of the NEW one. A step that made chi-square worse was never
        // undone: "reject" only doubled lambda and left the state where the bad
        // step had put it. Nothing could then be accepted, since the state, and
        // with it the chi-square, no longer changed. Lambda doubled until the
        // damped step fell below eps, and the fit reported convergence (flag 0)
        // at a point that was not a minimum.
        //
        // Now:
        //  - the state is the last ACCEPTED iterate (x_acc, obj_acc). A trial
        //    x_acc + dX is evaluated, and its actual reduction obj_acc - obj is
        //    compared with the reduction that the same step predicted;
        //  - a rejected trial returns to x_acc, and the step is re-solved there
        //    with a larger lambda from the stored residuals and partials, with
        //    no new integration;
        //  - convergence is tested on the UNDAMPED (Gauss-Newton) step at x_acc,
        //    and only once the damped step there is already below tolerance. A
        //    step made small by damping alone does not pass, and the reported
        //    state, chi-square, residuals and normal matrix all belong to x_acc.
        bool have_accepted_step = false;
        // The #477 scaled tolerance is built from the normal matrix at an accepted
        // state. That keeps the old guard: it may not fire on the seed, whose sigma
        // on a weakly determined object is large enough for the first step to pass.
        bool scaled_ok = false;

        chi2_final = HUGE_VAL;
        double rho_accept = 0.1;
        double lambda = (ARCSEC_PER_RAD * ARCSEC_PER_RAD) / 1000;

        // Last accepted iterate.
        struct reb_particle p_acc = p0;
        double a123_acc[3] = {a123[0], a123[1], a123[2]};
        double a123b_acc[3] = {a123b[0], a123b[1], a123b[2]};
        double obj_acc = HUGE_VAL;
        double chi2d_acc = HUGE_VAL;
        std::vector<residuals> resid_acc;
        std::vector<partials> partials_acc;
        Eigen::VectorXd prior_dx_acc;
        Eigen::MatrixXd C_acc;

        auto prior_offset = [&](void) {
            Eigen::VectorXd d;
            if (prior_info != nullptr)
            {
                d.resize(npar);
                d(0) = p0.x - x0(0);
                d(1) = p0.y - x0(1);
                d(2) = p0.z - x0(2);
                d(3) = p0.vx - x0(3);
                d(4) = p0.vy - x0(4);
                d(5) = p0.vz - x0(5);
                for (int k = 0; k < nactive; k++)
                    d(6 + k) = a123[active[k]] - x0(6 + k);
            }
            return d;
        };
        auto apply_step = [&](const Eigen::MatrixXd &d) {
            p0.x += d(0);
            p0.y += d(1);
            p0.z += d(2);
            p0.vx += d(3);
            p0.vy += d(4);
            p0.vz += d(5);
            for (int k = 0; k < nactive; k++)
                a123[active[k]] += d(6 + k);
            // Arc-B amplitudes occupy the second amplitude block (cols
            // 6+nactive..) in the per-arc fit.
            if (per_arc)
                for (int k = 0; k < nactive; k++)
                    a123b[active[k]] += d(6 + nactive + k);
        };
        auto restore_accepted = [&](void) {
            p0 = p_acc;
            for (int i = 0; i < 3; i++)
            {
                a123[i] = a123_acc[i];
                a123b[i] = a123b_acc[i];
            }
        };

        double pred = 0.0; // reduction of the objective predicted for the trial step
        Eigen::MatrixXd grad;
        double gain_gn_acc = HUGE_VAL; // g^T N^-1 g at the accepted state
        int n_rej = 0;                 // consecutive rejections at that state
        g_lm_exit = LMExitRecord();

        for (iters = 0; iters < iter_max; iters++)
        {
            // Evaluate the trial state p0 (the seed on the first pass).
            compute_residuals(ephem, p0, epoch,
                              detections,
                              resid_vec,
                              partials_vec,
                              forward_in_seq,
                              forward_out_seq,
                              reverse_in_seq,
                              reverse_out_seq,
                              nongrav_mask, a123, gofr,
                              per_arc ? a123b : nullptr);

            // #419 sequential update: offset of the trial from the prior mean, for
            // the prior gradient term Lambda0*(x - x0). Empty without a prior.
            Eigen::VectorXd prior_dx = prior_offset();

            // Solve for the next step at the reduced lambda an acceptance would
            // bring; a rejection discards it.
            compute_dX(resid_vec, partials_vec, W, dX, C, chi2, grad, 0.5 * lambda, npar,
                       prior_info, prior_info != nullptr ? &prior_dx : nullptr);

            double chi2_d = chi2(0, 0);

            // Full regularised objective for the gain ratio: data chi-square over
            // the new obs plus the prior quadratic (x - x0)^T Lambda0 (x - x0).
            // With a strong prior and few new obs the new-obs chi-square barely
            // moves, so scoring steps on the data term alone would stall the
            // damping; the prior term keeps it honest. The reported chi-square
            // (chi2_final) is always the data-only value.
            double obj = chi2_d;
            if (prior_info != nullptr)
                obj += prior_dx.dot((*prior_info) * prior_dx);

            // The seed is accepted as it stands. A trial is accepted when it
            // achieves at least rho_accept of the reduction its step predicted.
            // A NaN chi-square (a diverged trial) fails the comparison and is
            // rejected like any other bad step.
            bool accept;
            if (!have_accepted_step)
            {
                if (std::isnan(obj))
                {
                    // The seed itself cannot be evaluated: report failure.
                    chi2_final = chi2_d;
                    g_lm_exit.reason = LM_EXIT_SEED_NAN;
                    break;
                }
                accept = true;
            }
            else
            {
                accept = pred > 0.0 && (obj_acc - obj) > rho_accept * pred;
            }

            if (accept)
            {
                lambda *= 0.5;
                p_acc = p0;
                for (int i = 0; i < 3; i++)
                {
                    a123_acc[i] = a123[i];
                    a123b_acc[i] = a123b[i];
                }
                obj_acc = obj;
                chi2d_acc = chi2_d;
                resid_acc = resid_vec;
                partials_acc = partials_vec;
                prior_dx_acc = prior_dx;
                C_acc = C;
                scaled_ok = have_accepted_step; // not on the seed (#477 guard)
                have_accepted_step = true;
                n_rej = 0;
            }
            else
            {
                // Return to the accepted state and re-solve with more damping.
                lambda *= 2.0;
                n_rej++;
                restore_accepted();
                compute_dX(resid_acc, partials_acc, W, dX, C, chi2, grad, lambda, npar,
                           prior_info, prior_info != nullptr ? &prior_dx_acc : nullptr);
            }
            chi2_final = chi2d_acc;

            // Convergence, tested at each newly accepted state on the UNDAMPED step
            // there, so that damping alone cannot pass it: either that step is below
            // the tolerance, or the chi-square decrease it predicts, g^T N^-1 g, is
            // below CHI2_GAIN_TOL. Rejections leave the accepted state, and so the
            // verdict, unchanged.
            if (accept)
            {
                const Eigen::MatrixXd *Nconv = scaled_ok ? &C_acc : nullptr;
                Eigen::MatrixXd dX_gn, C_gn, chi2_gn, grad_gn;
                compute_dX(resid_acc, partials_acc, W, dX_gn, C_gn, chi2_gn, grad_gn, 0.0, npar,
                           prior_info, prior_info != nullptr ? &prior_dx_acc : nullptr);
                const double gain_gn = -(grad_gn.transpose() * dX_gn)(0, 0);
                gain_gn_acc = std::isfinite(gain_gn) ? gain_gn : HUGE_VAL;
                const bool step_ok = converged(dX_gn, eps, chi2d_acc, Nconv, conv_frac);
                if (step_ok || (std::isfinite(gain_gn) && gain_gn < CHI2_GAIN_TOL))
                {
                    flag = 0;
                    g_lm_exit.reason = step_ok ? LM_EXIT_STEP : LM_EXIT_GAIN;
                    break;
                }
            }

            else if (n_rej >= STALL_REJECTIONS && gain_gn_acc < CHI2_STALL_TOL)
            {
                flag = 0; // at the minimum to within the noise floor
                g_lm_exit.reason = LM_EXIT_STALL;
                break;
            }

            // Take the trial step.
            pred = (dX.transpose() * (lambda * dX - grad))(0, 0);
            apply_step(dX);
        }
        // A fit that reaches iter_max at a state whose undamped step predicts a
        // negligible decrease is at its minimum: report it as converged.
        if (flag != 0 && have_accepted_step && iters == iter_max && gain_gn_acc < CHI2_STALL_TOL)
        {
            flag = 0;
            g_lm_exit.reason = LM_EXIT_ITERMAX_AT_MIN;
        }
        else if (flag != 0 && iters == iter_max)
            g_lm_exit.reason = LM_EXIT_ITERMAX;
        g_lm_exit.gain_gn = std::isfinite(gain_gn_acc) && gain_gn_acc != HUGE_VAL ? gain_gn_acc : -1.0;
        g_lm_exit.n_rej = n_rej;

        // Report the last accepted iterate, whatever ended the loop: its state,
        // data chi-square, residuals, partials and undamped normal matrix agree.
        if (have_accepted_step)
        {
            restore_accepted();
            resid_vec = resid_acc;
            partials_vec = partials_acc;
            C = C_acc;
            chi2_final = chi2d_acc;
        }

        // Degrees of freedom for the reduced-chi-square quality check. In an
        // ordinary fit the npar parameters are estimated from the observations, so
        // dof = rows - npar. In a #419 sequential update those npar parameters are
        // constrained by the prior information (Lambda0), not consumed from the new
        // observations, so the data-only chi-square (chi2_final) is assessed over
        // the new-obs rows themselves. Skip the check when there are no rows to
        // avoid a divide-by-zero (a prior-only update, which the driver avoids).
        //
        // dof is signed: with fewer residual rows than parameters (e.g. two
        // astrometric observations, 4 rows for 6 parameters) rows - npar is
        // negative. As size_t it wrapped to ~1.8e19, which made the check below
        // pass for any chi-square. Such a fit is not determined by the data, so a
        // converged one is reported as flag 10 instead of being accepted. dof == 0
        // (exactly determined) skips the chi-square check, as before.
        long nrows = (long)total_residual_rows(detections);
        long ndof = (prior_info != nullptr) ? nrows : (nrows - (long)npar);
        double thresh = 10.0;
        if (ndof > 0 && (chi2_final / (double)ndof) > thresh)
        {
            flag = 2;
        }
        if (ndof < 0 && flag == 0)
        {
            flag = 10;
        }

        // Covariance and rank check from a scaled, column-pivoting QR of the
        // undamped weighted Jacobian at the reported state (see
        // covariance_from_jacobian), rather than from C.inverse(). A converged fit
        // whose scaled Jacobian is rank deficient is reported as flag 11: the data
        // do not determine every parameter, and the covariance is not usable.
        if (have_accepted_step)
        {
            const Eigen::MatrixXd A_w =
                weighted_jacobian(resid_vec, partials_vec, W, npar, prior_info);
            const JacobianCovariance jc = covariance_from_jacobian(A_w);
            cov = jc.cov;
            if (!jc.full_rank && flag == 0)
            {
                flag = FLAG_RANK_DEFICIENT;
            }
        }
        else
        {
            cov = C.inverse();
        }

        // Degeneracy guard for the non-grav fit (issue #351). Report the fit as
        // weakly constrained (flag = 6), so the driver falls back to the
        // six-parameter solution, only when the covariance cannot support an
        // amplitude at all: a non-positive or non-finite variance means the
        // inverse has lost that column.
        //
        // This used to reject on the conditioning of the whole npar x npar
        // correlation matrix, which is not a statement about the non-grav column.
        // A six-parameter orbit fit is itself strongly correlated, so the test was
        // dominated by the orbit underneath: on (6489) Golevka the state block
        // alone has rcond 2.6e-10, twenty-five times below the old 1e-8 threshold,
        // while A2 correlates with the state at only 0.91 to 0.93. Radar tightens
        // the state and lowers that rcond further, so adding seven radar
        // observations to 2062 Aten's 980 optical ones turned a reported
        // A2 = -14.96 +/- 1.70 into NaN. Better data made the fit be rejected.
        //
        // The concern the old test was standing in for -- a contaminated,
        // over-confident amplitude -- was a symptom of the step being taken from
        // the squared-condition normal matrix, and does not survive that fix. A
        // ten-day arc now returns A2 with an uncertainty five million times its
        // own value, which tells the caller exactly what it needs to know, and
        // unlike a significance test it does not suppress a well-constrained null.
        if (nactive > 0 && flag == 0)
        {
            for (int j = 6; j < npar; j++)
            {
                if (!(cov(j, j) > 0.0) || !std::isfinite(cov(j, j)))
                {
                    flag = 6;
                    break;
                }
            }
        }

        // Report the fitted non-grav params back to the caller. cov is the joint
        // npar x npar covariance; the caller reads its non-grav diagonal entries
        // for the parameter uncertainties.
        if (nactive > 0 && a123io)
            for (int i = 0; i < 3; i++)
                a123io[i] = a123[i];
        if (per_arc && nactive > 0 && a123_fwd_io)
            for (int i = 0; i < 3; i++)
                a123_fwd_io[i] = a123b[i];

        return flag;
    }

    // Go through the detections in reverse order, looking for
    // a set of three detections such that each adjacent pair is
    // separated by more than interval_min and less than interval_max.
    std::vector<std::vector<size_t>> IOD_indices(std::vector<Observation> &detections,
                                                 double interval0_min,
                                                 double interval0_max,
                                                 double interval1_min,
                                                 double interval1_max,
                                                 size_t max_count,
                                                 size_t i_start)
    {

        size_t cnt = 0;
        std::vector<std::vector<size_t>> res;
        for (int i = i_start; i >= 2; i--)
        {

            size_t idx_i = (size_t)i;
            Observation d2 = detections[idx_i];
            double t2 = d2.epoch;

            for (int j = i - 1; j >= 1; j--)
            {

                size_t idx_j = (size_t)j;
                Observation d1 = detections[j];
                double t1 = d1.epoch;

                if (fabs(t2 - t1) < interval0_min || fabs(t2 - t1) >= interval0_max)
                    continue;

                for (int k = j - 1; k >= 0; k--)
                {

                    size_t idx_k = (size_t)k;
                    Observation d0 = detections[idx_k];
                    double t0 = d0.epoch;

                    if (fabs(t1 - t0) < interval1_min || fabs(t1 - t0) >= interval1_max)
                        continue;

                    cnt++;

                    if (cnt > max_count)
                        return res;

                    res.push_back({idx_k, idx_j, idx_i});
                    // printf("%lu %lu %lu %lf %lf %lf\n", idx_k, idx_j, idx_i, t0, t1, t2);
                }
            }
        }

        return res;
    }

    // Initial orbit and covariance matrix
    // Table of times, observations and uncertainties:
    // x, y, z unit vectors; dRA, dDec (and possibly covariance)
    // Table of observatory positions at the observation times

    // Incorporate these types of observations:
    // astrometry (unit vector)
    // radar: range and doppler
    // shift+stack

    struct assist_ephem * get_ephem(std::string cache_dir)
    {
        std::string ephem_kernel = cache_dir + "/linux_p1550p2650.440";
        std::string small_bodies_kernel = cache_dir + "/sb441-n16.bsp";

        // Allocate space for the string plus the null-terminator
        char *ephem_kernel_char = new char[ephem_kernel.length() + 1];
        std::strncpy(ephem_kernel_char, ephem_kernel.c_str(), ephem_kernel.length());
        ephem_kernel_char[ephem_kernel.length()] = '\0'; // Ensure null-termination

        char *small_bodies_kernel_char = new char[small_bodies_kernel.length() + 1];
        std::strncpy(small_bodies_kernel_char, small_bodies_kernel.c_str(), small_bodies_kernel.length());
        small_bodies_kernel_char[small_bodies_kernel.length()] = '\0'; // Ensure null-termination

        struct assist_ephem *ephem = assist_ephem_create(ephem_kernel_char, small_bodies_kernel_char);
        if (!ephem)
        {
            printf("Cannot create ephemeris structure.\n");
            exit(-1);
        }
        return ephem;
    }

    FitResult run_from_vector_with_initial_guess(struct assist_ephem *ephem,
                                                  FitResult initial_guess,
                                                  std::vector<Observation> &detections,
                                                  size_t iter_max = 100,
                                                  int nongrav_mask = 0,
                                                  std::vector<double> gofr = {},
                                                  bool per_arc = false,
                                                  double conv_frac = 0.0)
    {
        int success = 1;
        size_t iters;
        double chi2_final;
        long dof;

        // Non-grav g(r) law [alpha,nm,nn,nk,r0]; empty -> the default inverse-square.
        if (!gofr.empty() && gofr.size() != 5)
            throw std::invalid_argument("gofr must have 5 elements [alpha, nm, nn, nk, r0]");
        const double *gofr_ptr = gofr.empty() ? nullptr : gofr.data();

        std::vector<residuals> resid_vec(detections.size());
        std::vector<partials> partials_vec(detections.size());

        double eps = 1e-12;

        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> cov;
        int flag;

        reb_particle p1;

        p1.x = initial_guess.state[0];
        p1.y = initial_guess.state[1];
        p1.z = initial_guess.state[2];
        p1.vx = initial_guess.state[3];
        p1.vy = initial_guess.state[4];
        p1.vz = initial_guess.state[5];
        double epoch = initial_guess.epoch;

        // Seed [A1,A2,A3] from the initial guess for the params being fit (#351).
        double a123[3] = {initial_guess.a1, initial_guess.a2, initial_guess.a3};
        // Per-arc (piecewise-constant) fit: arc-B amplitudes seeded from the
        // guess's _arc2 fields (or from arc A when those are zero, handled inside
        // orbit_fit). The fit epoch is expected to sit between the two apparitions.
        double a123b[3] = {initial_guess.a1_arc2, initial_guess.a2_arc2,
                           initial_guess.a3_arc2};

        flag = orbit_fit(
            ephem,
            p1,
            epoch,
            detections,
            resid_vec,
            partials_vec,
            iters,
            chi2_final,
            cov,
            eps,
            iter_max,
            nongrav_mask,
            a123,
            nullptr, // prior_info (ordinary LSQ)
            gofr_ptr,
            per_arc,
            per_arc ? a123b : nullptr,
            conv_frac);

        int nactive = 0;
        std::vector<int> active;
        for (int i = 0; i < 3; i++)
            if (nongrav_mask & (1 << i))
            {
                active.push_back(i);
                nactive++;
            }
        int npar = per_arc ? 6 + 2 * nactive : 6 + nactive;
        dof = (long)total_residual_rows(detections) - (long)npar;

        FitResult result;
	
        result.method = "orbit_fit";
        result.flag = flag;

        result.epoch = epoch;
        result.csq = chi2_final;
        result.ndof = dof;
        result.niter = iters;
        result.exit_reason = g_lm_exit.reason;
        result.gain_gn = g_lm_exit.gain_gn;
        result.n_rej = g_lm_exit.n_rej;
        result.state[0] = p1.x;
        result.state[1] = p1.y;
        result.state[2] = p1.z;
        result.state[3] = p1.vx;
        result.state[4] = p1.vy;
        result.state[5] = p1.vz;

	if (flag == 0) {
            // Populate our covariance matrix (the 6x6 state block; for a joint
            // state+A2 fit this is the marginal state covariance, the top-left
            // block of the 7x7 inverse).
            for (int i = 0; i < 6; i++)
            {
                for (int j = 0; j < 6; j++)
                {
                    // flatten the covariance matrix
                    result.cov[(i * 6) + j] = cov(i, j);
                }
            }
        }

        // Non-grav results (issue #351): fitted values + 1-sigma uncertainties
        // from the corresponding diagonal entries of the joint covariance. Active
        // params are column 6+k for the k-th active param; inactive stay at zero.
        result.nongrav_mask = nongrav_mask;
        result.per_arc = per_arc;
        result.a1 = a123[0];
        result.a2 = a123[1];
        result.a3 = a123[2];
        double *unc[3] = {&result.a1_unc, &result.a2_unc, &result.a3_unc};
        for (int k = 0; k < nactive; k++)
            *unc[active[k]] =
                (flag == 0 && cov.rows() >= npar) ? std::sqrt(cov(6 + k, 6 + k)) : NAN;

        // Joint covariance beyond the state block, so predictions and
        // propagations can carry the amplitude uncertainty and its correlation
        // with the state. Per-arc fits are excluded: their amplitudes switch at
        // an arc boundary that a single propagation does not model.
        if (flag == 0 && !per_arc && nactive > 0 && cov.rows() >= 6 + nactive)
        {
            for (int k = 0; k < nactive; k++)
            {
                for (int i = 0; i < 6; i++)
                    result.ng_cross[i * 3 + active[k]] = cov(i, 6 + k);
                for (int l = 0; l < nactive; l++)
                    result.ng_cov[active[k] * 3 + active[l]] = cov(6 + k, 6 + l);
            }
        }
        if (nactive > 0 && gofr_ptr)
            for (int i = 0; i < 5; i++)
                result.gofr[i] = gofr_ptr[i];

        // Per-arc fit: arc B (later apparition) amplitudes live in the second
        // amplitude block (cov columns 6+nactive..). a1/a2/a3 above are arc A.
        if (per_arc)
        {
            result.a1_arc2 = a123b[0];
            result.a2_arc2 = a123b[1];
            result.a3_arc2 = a123b[2];
            double *uncb[3] = {&result.a1_arc2_unc, &result.a2_arc2_unc,
                               &result.a3_arc2_unc};
            for (int k = 0; k < nactive; k++)
                *uncb[active[k]] =
                    (flag == 0 && cov.rows() >= npar)
                        ? std::sqrt(cov(6 + nactive + k, 6 + nactive + k))
                        : NAN;
        }

	return result;

    }

    // #419 sequential / information-filter update. Refine a prior orbit fit using
    // ONLY new observations, folding the previously-fit observations in through
    // their Gaussian summary (the prior state + covariance). To the extent the
    // prior is well approximated by a Gaussian at its mean, the result equals a
    // full batch refit over old+new observations -- the assumption the Python
    // driver guards with a nonlinearity check and a full-refit fallback. The fit
    // epoch is pinned to the prior's epoch, so the prior covariance needs no
    // state-transition propagation.
    //
    // The prior is passed as a covariance (FitResult.cov); the information matrix
    // Lambda0 = P0^-1 is formed here via a Cholesky (LLT) solve. Passing the prior
    // as a covariance rather than a raw information matrix keeps the boundary
    // square-root-friendly: a future SRIF variant can carry the Cholesky factor of
    // Lambda0 through this same signature without changing callers.
    FitResult run_sequential_update(struct assist_ephem *ephem,
                                    FitResult prior,
                                    std::vector<Observation> &new_detections,
                                    size_t iter_max = 100)
    {
        size_t iters = 0;
        double chi2_final = HUGE_VAL;
        double eps = 1e-12;
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> cov;

        std::vector<residuals> resid_vec(new_detections.size());
        std::vector<partials> partials_vec(new_detections.size());

        double epoch = prior.epoch; // pin the update epoch to the prior

        FitResult result;
        result.method = "sequential_update";
        result.epoch = epoch;
        result.nongrav_mask = 0;
        for (int i = 0; i < 6; i++)
            result.state[i] = prior.state[i]; // fallback state if the update fails

        // Prior information matrix Lambda0 = P0^-1 (6x6 state block). P0 is a fit
        // covariance, hence symmetric positive-definite; the LLT (Cholesky) solve
        // is its stable inverse and the natural SRIF upgrade point.
        Eigen::Matrix<double, 6, 6> P0;
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                P0(i, j) = prior.cov[i * 6 + j];

        Eigen::LLT<Eigen::Matrix<double, 6, 6>> llt(P0);
        if (llt.info() != Eigen::Success)
        {
            // Prior covariance not positive-definite (a degenerate prior); the
            // information update is ill-posed. Flag failure so the driver falls
            // back to a full refit over all observations.
            result.flag = 7;
            return result;
        }
        Eigen::MatrixXd Lambda0 = llt.solve(Eigen::Matrix<double, 6, 6>::Identity());

        reb_particle p1;
        p1.x = prior.state[0];
        p1.y = prior.state[1];
        p1.z = prior.state[2];
        p1.vx = prior.state[3];
        p1.vy = prior.state[4];
        p1.vz = prior.state[5];

        int flag = orbit_fit(
            ephem, p1, epoch, new_detections,
            resid_vec, partials_vec, iters, chi2_final, cov,
            eps, iter_max, /*nongrav_mask=*/0, /*a123io=*/nullptr, &Lambda0);

        result.flag = flag;
        result.csq = chi2_final;
        // #419 dof convention: the prior supplies the npar parameter constraints,
        // so the data-only chi-square is assessed over the new-obs rows.
        result.ndof = total_residual_rows(new_detections);
        result.niter = iters;
        result.exit_reason = g_lm_exit.reason;
        result.gain_gn = g_lm_exit.gain_gn;
        result.n_rej = g_lm_exit.n_rej;
        result.state[0] = p1.x;
        result.state[1] = p1.y;
        result.state[2] = p1.z;
        result.state[3] = p1.vx;
        result.state[4] = p1.vy;
        result.state[5] = p1.vz;
        if (flag == 0)
        {
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 6; j++)
                    result.cov[i * 6 + j] = cov(i, j); // posterior (Lambda0 + BtWB)^-1
        }
        return result;
    }

// Universal-BK fit (LM driver in BK basis).  Inlined here, inside
// `namespace orbit_fit`, so all of layup's existing Cartesian-fit
// helpers (compute_residuals, create_sequences, get_weight_matrix,
// converged) and the Observation/FitResult types are in scope without
// forward declarations.  Math primitives come from bk_basis.cpp,
// included at the top of orbit_fit.cpp.
#include "bk_fit.cpp"

// Universal-BK 5-parameter linear IOD.  Same inlining rationale as
// bk_fit.cpp above -- inlined inside `namespace orbit_fit` so that
// Observation, FitResult, SPEED_OF_LIGHT, and the bk_basis primitives
// are all in scope.
#include "bk_iod.cpp"

// Epoch propagation (issue #578). After bk_iod.cpp because it uses
// add_variational_particles and apply_ias15_adaptive_mode from above.
#include "propagate.cpp"

#ifdef Py_PYTHON_H
    static void orbit_fit_bindings(py::module &m)
    {
        py::class_<assist_ephem>(m, "assist_ephem");
        m.def("orbit_fit", &orbit_fit::orbit_fit, R"pbdoc(Core orbit fit function.)pbdoc");
        m.def("get_ephem", &orbit_fit::get_ephem, R"pbdoc(get ephemeris)pbdoc");
        m.def("run_from_vector_with_initial_guess",
              &orbit_fit::run_from_vector_with_initial_guess,
              py::arg("ephem"), py::arg("initial_guess"),
              py::arg("detections"), py::arg("iter_max") = 100,
              py::arg("nongrav_mask") = 0,
              py::arg("gofr") = std::vector<double>{},
              py::arg("per_arc") = false,
              py::arg("conv_frac") = 0.0,
              R"pbdoc(
                Takes an assist_ephem object, a vector of observations, an
                initial guess, and (optionally) a cap on LM iterations
                (`iter_max`, default 100), and runs orbit fit. Reducing
                iter_max gives a cheap screening pass for use in
                multi-candidate IOD picker loops.

                per_arc=True fits piecewise-constant per-apparition non-grav
                amplitudes (comet linkage): the state and g(r) are shared, but the
                earlier arc (observations before the fit epoch) and later arc (after)
                each get their own [A1,A2,A3]. Place the fit epoch between the two
                apparitions. Results: a1/a2/a3 = earlier arc, a{1,2,3}_arc2 = later.
            )pbdoc");
        m.def("run_sequential_update",
              &orbit_fit::run_sequential_update,
              py::arg("ephem"), py::arg("prior"),
              py::arg("new_detections"), py::arg("iter_max") = 100,
              R"pbdoc(
                Sequential / information-filter orbit update (issue #419). Takes a
                prior FitResult (its state, 6x6 covariance and epoch summarise the
                previously-fit observations) and ONLY the new observations, and
                returns the updated fit. The prior covariance enters as the
                information matrix Lambda0 = P0^-1 added to the normal equations, so
                the result equals a full batch refit over old+new observations when
                the prior is locally Gaussian. The epoch is pinned to the prior's.
                Fails (flag != 0) if the prior covariance is not positive-definite.
            )pbdoc");
        m.def("residuals_at_state", &orbit_fit::residuals_at_state,
              py::arg("ephem"), py::arg("fit"), py::arg("detections"), py::arg("cov"),
              R"pbdoc(
                Per-observation residuals + mapped covariance at a fixed state,
                using the fit's efficient forward+backward single-pass integration
                (a fast replacement for predict_sequence in the outlier-rejection
                loop). Returns, per detection: [x_resid, y_resid (radians),
                cov00, cov01, cov11 (the 2x2 B*cov*B^T), n_resid].
            )pbdoc");
        m.def("set_ias15_min_dt", &orbit_fit::set_ias15_min_dt,
              py::arg("days"),
              R"pbdoc(
                Set a floor on IAS15's adaptive step size in days. Default
                0 = no floor. A typical safe value is 1e-3 (~86 s): bounds
                worst-case LM-iteration wall time on phantom IOD roots
                whose trajectories pass close to Earth, at the cost of a
                few arcsec of accuracy in real close encounters.
            )pbdoc");
        m.def("get_ias15_min_dt", &orbit_fit::get_ias15_min_dt,
              R"pbdoc(Current IAS15 min-dt floor in days (0 = off).)pbdoc");
        m.def("set_ias15_adaptive_mode", &orbit_fit::set_ias15_adaptive_mode,
              py::arg("mode"),
              R"pbdoc(
                Override IAS15's adaptive step-size controller. -1 (default)
                leaves ASSIST's choice, which is the legacy mode 1. Set 2 to
                use the newer (Pham, Rein & Spiegel 2024) controller. Applied
                after assist_attach, which forces mode 1.
            )pbdoc");
        m.def("get_ias15_adaptive_mode", &orbit_fit::get_ias15_adaptive_mode,
              R"pbdoc(Current IAS15 adaptive_mode override (-1 = ASSIST default).)pbdoc");
    }
#endif /* Py_PYTHON_H */

} // namespace: orbit_fit
