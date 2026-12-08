//
// Copyright (c) 2026 INRIA
//
// Tests for check_complementarity. Without it, a point whose multipliers sit
// on inactive constraints can be reported as solved: the dual residual only
// needs C^T z to be balanced, and the duality gap only sums multipliers over
// the active set. With it, the solver has to iterate to a complementary point.
#include <algorithm>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <Eigen/Core>
#include <Eigen/Sparse>
#include <proxsuite/proxqp/dense/dense.hpp>
#include <proxsuite/proxqp/sparse/sparse.hpp>

using T = double;
using namespace proxsuite;

namespace {

using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;

const T inf = helpers::infinite_bound<T>::value();

// min 1/2 x^T x + g^T x  s.t.  l <= C x <= u, optionally warm started at (x0, z0)
struct Problem
{
  Vec g;
  Mat C;
  Vec l;
  Vec u;
  Vec x0;
  Vec z0;
  Vec x_opt;
};

// per row min(|z_i|, distance of C_i x from the bound z_i belongs to): zero at
// a complementary point, finite for infinite bounds
T
complementarity(const Problem& p, const Vec& x, const Vec& z)
{
  const Vec Cx = p.C * x;
  T worst = 0;
  for (Eigen::Index i = 0; i < z.size(); ++i) {
    if (z(i) > 0) {
      worst = std::max(worst, std::min(z(i), std::max(p.u(i) - Cx(i), T(0))));
    } else if (z(i) < 0) {
      worst = std::max(worst, std::min(-z(i), std::max(Cx(i) - p.l(i), T(0))));
    }
  }
  return worst;
}

template<typename QP>
void
configure(QP& qp, bool warm_start)
{
  qp.settings.eps_abs = 1e-9;
  qp.settings.check_complementarity = true;
  qp.settings.eps_complementarity_abs = 1e-9;
  if (warm_start) {
    qp.settings.initial_guess = proxqp::InitialGuessStatus::WARM_START;
  }
}

struct Outcome
{
  proxqp::QPSolverOutput status;
  Vec x;
  T complementarity;
};

Outcome
solve_dense(const Problem& p, bool warm_start)
{
  const Eigen::Index n = p.C.cols(), n_in = p.C.rows();
  proxqp::dense::QP<T> qp(n, 0, n_in);
  configure(qp, warm_start);
  qp.init(Mat::Identity(n, n), p.g, nullopt, nullopt, p.C, p.l, p.u);
  if (warm_start) {
    qp.solve(p.x0, nullopt, p.z0);
  } else {
    qp.solve();
  }
  return { qp.results.info.status,
           qp.results.x,
           complementarity(p, qp.results.x, qp.results.z) };
}

Outcome
solve_sparse(const Problem& p, bool warm_start)
{
  const Eigen::Index n = p.C.cols(), n_in = p.C.rows();
  proxqp::sparse::QP<T, int> qp(n, 0, n_in);
  configure(qp, warm_start);
  Eigen::SparseMatrix<T, Eigen::ColMajor, int> H =
    Mat(Mat::Identity(n, n)).sparseView();
  Eigen::SparseMatrix<T, Eigen::ColMajor, int> C = Mat(p.C).sparseView();
  qp.init(H, p.g, nullopt, nullopt, C, p.l, p.u);
  if (warm_start) {
    qp.solve(p.x0, nullopt, p.z0);
  } else {
    qp.solve();
  }
  return { qp.results.info.status,
           qp.results.x,
           complementarity(p, qp.results.x, qp.results.z) };
}

void
check_solved(const Outcome& o, const Problem& p)
{
  CHECK(o.status == proxqp::QPSolverOutput::PROXQP_SOLVED);
  CHECK(o.complementarity <= 1e-9);
  CHECK((o.x - p.x_opt).lpNorm<Eigen::Infinity>() <= 1e-6);
}

// two identical rows carrying opposite multipliers: C^T z = 0, so the warm
// started point has an exactly zero dual residual and x is already optimal
Problem
cancelling_multipliers(T bound)
{
  Problem p;
  p.g = Vec::Zero(1);
  p.C = Mat(2, 1);
  p.C << 1., 1.;
  p.l = Vec(2);
  p.l << -bound, -bound;
  p.u = Vec(2);
  p.u << bound, bound;
  p.x0 = Vec::Zero(1);
  p.z0 = Vec(2);
  p.z0 << 0.5, -0.5;
  p.x_opt = Vec::Zero(1);
  return p;
}

} // namespace

TEST_CASE("complementarity: multipliers on rows at an infinite bound")
{
  const Problem p = cancelling_multipliers(inf);
  check_solved(solve_dense(p, true), p);
  check_solved(solve_sparse(p, true), p);
}

TEST_CASE("complementarity: multipliers on rows at a finite but distant bound")
{
  const Problem p = cancelling_multipliers(1e6);
  check_solved(solve_dense(p, true), p);
  check_solved(solve_sparse(p, true), p);
}

TEST_CASE("complementarity: multiplier on a structurally zero row")
{
  Problem p;
  p.g = Vec::Zero(2);
  p.C = Mat(2, 2);
  p.C << 1., 0., 0., 0.;
  p.l = Vec(2);
  p.l << -1., -inf;
  p.u = Vec(2);
  p.u << 1., inf;
  p.x0 = Vec::Zero(2);
  p.z0 = Vec(2);
  p.z0 << 0., 0.5;
  p.x_opt = Vec::Zero(2);
  check_solved(solve_dense(p, true), p);
  check_solved(solve_sparse(p, true), p);
}

TEST_CASE("complementarity: active bounds still converge")
{
  // min 1/2 |x - (2, -2)|^2  s.t.  -1 <= x <= 1: both bounds active, x = (1, -1)
  Problem p;
  p.g = Vec(2);
  p.g << -2., 2.;
  p.C = Mat::Identity(2, 2);
  p.l = Vec::Constant(2, -1.);
  p.u = Vec::Constant(2, 1.);
  p.x0 = Vec::Zero(2);
  p.z0 = Vec::Zero(2);
  p.x_opt = Vec(2);
  p.x_opt << 1., -1.;
  for (bool warm_start : { false, true }) {
    check_solved(solve_dense(p, warm_start), p);
    check_solved(solve_sparse(p, warm_start), p);
  }
}
