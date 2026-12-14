#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

// This code requires the following:
// 1. The rebound library
// 2. The assist library
// 3. The Eigen header-only library
//
// It will probably need either pybind11, eigenpy, or something like
// that to connect it to python

// To Do:
// 1. Set up a make file, or something like that.
// 2. Make sure that the physical constants are consistent
//    with the rest of the code
// 3. Work on getting better data weights.
// 4. Work on outlier rejection.
// 5. Write code to handle doppler and range observations
// 6. Write code to handle shift+stack observations (RA/Dec + rates)

// Compile with something like this
// g++ -std=c++17 -I../..//src/ -I../../../rebound/src/ -I/Users/mholman/eigen-3.4.0 -Wl,-rpath,./ -Wpointer-arith -D_GNU_SOURCE -O3 -fPIC -I/usr/local/include -Wall -g  -Wno-unknown-pragmas -D_APPLE -DSERVER -DGITHASH=e99d8d73f0aa7fb7bf150c680a2d581f43d3a8be gauss.cpp -L. -lassist -lrebound -L/usr/local/lib -o gauss

#include <iostream>
#include <cstdio>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <complex>
#include "../detection.cpp"
#include "../orbit_fit/fit_result.cpp"

namespace orbit_fit
{

#include "gauss.h"

    using namespace Eigen;

    // template for gauss
    // pass in three detections
    std::optional<std::vector<FitResult>> gauss(double MU_BARY, orbit_fit::Observation &o1_in, orbit_fit::Observation &o2_in, orbit_fit::Observation &o3_in, double min_distance, double SPEED_OF_LIGHT)
    {
        // Create a vector of pointers to observations for sorting by epoch
        std::vector<orbit_fit::Observation> triplet = {o1_in, o2_in, o3_in};
        std::sort(triplet.begin(), triplet.end(), [](const orbit_fit::Observation a, const orbit_fit::Observation b)
                  { return a.epoch < b.epoch; });

        // Get the observer positions and pointing directions
        Eigen::Vector3d o1 = {
            triplet[0].observer_position[0],
            triplet[0].observer_position[1],
            triplet[0].observer_position[2],
        };
        Eigen::Vector3d o2 = {
            triplet[1].observer_position[0],
            triplet[1].observer_position[1],
            triplet[1].observer_position[2],
        };
        Eigen::Vector3d o3 = {
            triplet[2].observer_position[0],
            triplet[2].observer_position[1],
            triplet[2].observer_position[2],
        };
        // Eigen::Vector3d o2 = {triplet[1].xe, triplet[1].ye, triplet[1].ze};
        // Eigen::Vector3d o3 = {triplet[2].xe, triplet[2].ye, triplet[2].ze};

        // this will need to be generalized better and not assume it's astrometry
        // could we make ObservationType a parent class?
        Eigen::Vector3d rho1 = triplet[0].rho_hat;
        Eigen::Vector3d rho2 = triplet[1].rho_hat;
        Eigen::Vector3d rho3 = triplet[2].rho_hat;

        double t1 = triplet[0].epoch;
        double t2 = triplet[1].epoch;
        double t3 = triplet[2].epoch;

        double tau1 = t1 - t2;
        double tau3 = t3 - t2;
        double tau = t3 - t1;

        // Compute cross products
        Eigen::Vector3d p1 = rho2.cross(rho3);
        Eigen::Vector3d p2 = rho1.cross(rho3);
        Eigen::Vector3d p3 = rho1.cross(rho2);

        double d0 = rho1.dot(p1);

        // Gauss's method divides through by d0, the scalar triple product of the
        // three lines of sight rho1 . (rho2 x rho3). It vanishes when the three
        // pointings are coplanar/degenerate (e.g. identical directions), leaving
        // the topocentric range indeterminate. A real triplet -- even a 1-day arc
        // -- keeps |d0| >~ 1e-8 thanks to the slight curvature of the apparent
        // path, so this small floor rejects only the singular geometry instead of
        // propagating a division by ~0 into a non-finite state.
        constexpr double D0_MIN = 1e-12;
        if (std::abs(d0) < D0_MIN)
        {
            return std::nullopt;
        }

        // Construct the 3x3 d matrix
        Eigen::Matrix3d d;
        d(0, 0) = o1.dot(p1);
        d(0, 1) = o1.dot(p2);
        d(0, 2) = o1.dot(p3);
        d(1, 0) = o2.dot(p1);
        d(1, 1) = o2.dot(p2);
        d(1, 2) = o2.dot(p3);
        d(2, 0) = o3.dot(p1);
        d(2, 1) = o3.dot(p2);
        d(2, 2) = o3.dot(p3);

        double a = (1.0 / d0) * (-d(0, 1) * (tau3 / tau) + d(1, 1) + d(2, 1) * (tau1 / tau));
        double b = (1.0 / (6.0 * d0)) * (d(0, 1) * ((tau3 * tau3) - (tau * tau)) * (tau3 / tau) +
                                         d(2, 1) * ((tau * tau) - (tau1 * tau1)) * (tau1 / tau));
        double e = o2.dot(rho2);
        double o2sq = o2.dot(o2);

        double aa = -((a * a) + 2.0 * a * e + o2sq);
        double bb = -2.0 * MU_BARY * b * (a + e);
        double cc = -std::pow(MU_BARY, 2) * (b * b);

        // Construct the 8x8 companion matrix for the polynomial
        Eigen::Matrix<double, 8, 8> mat = Eigen::Matrix<double, 8, 8>::Zero();
        mat(0, 1) = 1.0;
        mat(1, 2) = 1.0;
        mat(2, 3) = 1.0;
        mat(3, 4) = 1.0;
        mat(4, 5) = 1.0;
        mat(5, 6) = 1.0;
        mat(6, 7) = 1.0;
        mat(7, 0) = -cc;
        mat(7, 3) = -bb;
        mat(7, 6) = -aa;

        // Compute the eigenvalues of the companion matrix
        Eigen::ComplexEigenSolver<Eigen::Matrix<double, 8, 8>> ces(mat);
        if (ces.info() != Eigen::Success)
        {
            return std::nullopt;
        }

        // Keep the companion-matrix eigenvalues that are physical ranges: real
        // (imaginary part below a 1e-10 tolerance -- the eigensolver leaves tiny
        // numerical imaginary parts on genuinely real roots) and beyond
        // min_distance.
        std::vector<double> roots;
        for (int i = 0; i < ces.eigenvalues().size(); ++i)
        {
            std::complex<double> eig = ces.eigenvalues()[i];
            if (std::abs(eig.imag()) < 1e-10 && eig.real() > min_distance)
            {
                roots.push_back(eig.real());
            }
        }
        if (roots.empty())
        {
            return std::nullopt;
        }

        // Roots whose topocentric range is not positive are dropped in the loop
        // below, so res can still come out empty.
        std::sort(roots.begin(), roots.end(), [](const double a, const double b)
                  { return a > b; });

        std::vector<FitResult> res;
        for (double root : roots)
        {
            double root3 = std::pow(root, 3);

            // Compute a1
            double num1 = 6.0 * (d(2, 0) * (tau1 / tau3) + d(1, 0) * (tau / tau3)) * root3 +
                          MU_BARY * d(2, 0) * ((tau * tau) - (tau1 * tau1)) * (tau1 / tau3);
            double den1 = 6.0 * root3 + MU_BARY * ((tau * tau) - (tau3 * tau3));
            double a1 = (1.0 / d0) * ((num1 / den1) - d(0, 0));

            // Compute a2 and a3
            double a2 = a + (MU_BARY * b) / root3;

            // a2 is the topocentric range at t2, measured along rho2. The
            // polynomial's root is |r2|, the distance from the barycentre, so a
            // root can be real and large while a2 is negative: the object would
            // be behind the observer. Classical Gauss IOD discards such roots.
            // Keeping one is not harmless: the optical residual is the same at a
            // detection and at its antipode, so LM from this root can converge on
            // the mirrored orbit with a good chi-square (#613).
            if (!(a2 > 0.0))
            {
                continue;
            }

            double num3 = 6.0 * (d(0, 2) * (tau3 / tau1) - d(1, 2) * (tau / tau1)) * root3 +
                          MU_BARY * d(0, 2) * ((tau * tau) - (tau3 * tau3)) * (tau3 / tau1);
            double den3 = 6.0 * root3 + MU_BARY * ((tau * tau) - (tau1 * tau1));
            double a3 = (1.0 / d0) * ((num3 / den3) - d(2, 2));

            // Compute position vectors
            Eigen::Vector3d r1 = o1 + a1 * rho1;
            Eigen::Vector3d r2 = o2 + a2 * rho2;
            Eigen::Vector3d r3 = o3 + a3 * rho3;

            // Calculate f and g functions
            double f1 = 1.0 - 0.5 * (MU_BARY / root3) * (tau1 * tau1);
            double f3 = 1.0 - 0.5 * (MU_BARY / root3) * (tau3 * tau3);
            double g1 = tau1 - (1.0 / 6.0) * (MU_BARY / root3) * (tau1 * tau1 * tau1);
            double g3 = tau3 - (1.0 / 6.0) * (MU_BARY / root3) * (tau3 * tau3 * tau3);

            // Solve for the velocity at t2
            Eigen::Vector3d v2 = (-f3 * r1 + f1 * r3) / (f1 * g3 - f3 * g1);

            // Extract components for clarity
            double x = r2.x();
            double y = r2.y();
            double z = r2.z();
            double vx = v2.x();
            double vy = v2.y();
            double vz = v2.z();

            // Apply light-time correction. The light travel time is set by the
            // distance from the observer, a2 (rho2 is a unit vector, and roots
            // with a2 <= 0 were skipped above), not by |r2|, the distance from
            // the barycentre.
            double ltt = a2 / SPEED_OF_LIGHT;
            double corrected_t = triplet[1].epoch;
            corrected_t -= ltt;

            FitResult soln;
            soln.root = root;
            soln.epoch = corrected_t;
            soln.state = {x, y, z, vx, vy, vz};
            soln.method = "gauss";

            res.push_back(soln);
        }

        if (res.empty())
        {
            return std::nullopt;
        }
        return res;
    }

    static void gauss_bindings(py::module &m)
    {
        m.def("gauss", &orbit_fit::gauss);
    }

}
