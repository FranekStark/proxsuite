//
// Copyright (c) 2026 INRIA
//
// Tests for PROXQP_NON_FINITE. With a NaN in the data, none of the stopping
// tests can pass and every inner loop runs up to max_iter_in, so the solver
// used to return only after max_iter * max_iter_in iterations. It now stops
// before the first inner iteration.
#include <cstdlib>
#include <iterator>
#include <limits>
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
using SpMat = Eigen::SparseMatrix<T, Eigen::ColMajor, int>;

const Eigen::Index n = 10;
const Eigen::Index n_eq = 3;
const Eigen::Index n_in = 6;
const T NaN = std::numeric_limits<T>::quiet_NaN();
const T inf = std::numeric_limits<T>::infinity();

// strongly convex QP with box constraints that is feasible at x = 0
struct Data
{
  Mat H;
  Vec g;
  Mat A;
  Vec b;
  Mat C;
  Vec l;
  Vec u;
  Vec l_box;
  Vec u_box;
};

Data
make_data()
{
  std::srand(1);
  Data d;
  Mat M = Mat::Random(n, n);
  d.H = M * M.transpose() + Mat::Identity(n, n);
  d.g = Vec::Random(n);
  d.A = Mat::Random(n_eq, n);
  d.b = Vec::Zero(n_eq);
  d.C = Mat::Random(n_in, n);
  d.l = Vec::Constant(n_in, -1.);
  d.u = Vec::Constant(n_in, 1.);
  d.l_box = Vec::Constant(n, -2.);
  d.u_box = Vec::Constant(n, 2.);
  return d;
}

// the sparsity pattern of the clean data with the values of d, so that a NaN
// does not change the pattern
SpMat
sparse_view(const Mat& clean, const Mat& values)
{
  SpMat S = clean.sparseView();
  for (int k = 0; k < S.outerSize(); ++k) {
    for (SpMat::InnerIterator it(S, k); it; ++it) {
      it.valueRef() = values(it.row(), it.col());
    }
  }
  return S;
}

struct Poison
{
  const char* where;
  void (*apply)(Data&);
  bool in_H;
};

const Poison poisons[] = {
  { "H", [](Data& d) { d.H(3, 3) = NaN; }, true },
  { "H off-diagonal",
    [](Data& d) {
      d.H(3, 5) = NaN;
      d.H(5, 3) = NaN;
    },
    true },
  { "g", [](Data& d) { d.g(3) = NaN; }, false },
  { "A", [](Data& d) { d.A(1, 3) = NaN; }, false },
  { "b", [](Data& d) { d.b(1) = NaN; }, false },
  { "C", [](Data& d) { d.C(2, 3) = NaN; }, false },
  { "l", [](Data& d) { d.l(2) = NaN; }, false },
  { "u", [](Data& d) { d.u(2) = NaN; }, false },
  { "H infinite", [](Data& d) { d.H(3, 3) = inf; }, true },
  { "g infinite", [](Data& d) { d.g(3) = -inf; }, false },
};

// debug builds reject a non-finite H before the solver runs: it fails the
// symmetry check of Model::is_valid
bool
skipped(const Poison& p)
{
#ifndef NDEBUG
  return p.in_H;
#else
  (void)p;
  return false;
#endif
}

void
check_non_finite(proxqp::QPSolverOutput status, proxqp::isize iter)
{
  CHECK(status == proxqp::QPSolverOutput::PROXQP_NON_FINITE);
  CHECK(iter == 0);
}

} // namespace

// The data are set up with finite values, then updated with a non-finite
// value, then updated with the finite values again, as in an MPC loop. A
// non-finite value in init would also enter the preconditioner, which update
// keeps unless update_preconditioner is set.
TEST_CASE("non-finite: dense, NaN or infinite value in the data")
{
  const Data clean = make_data();
  auto poison_box = [](Data& d) { d.l_box(4) = NaN; };
  std::vector<Poison> cases(std::begin(poisons), std::end(poisons));
  cases.push_back({ "l_box", poison_box, false });
  for (const Poison& p : cases) {
    if (skipped(p)) {
      continue;
    }
    Data d = clean;
    p.apply(d);
    proxqp::dense::QP<T> qp(n, n_eq, n_in, true);
    qp.init(clean.H,
            clean.g,
            clean.A,
            clean.b,
            clean.C,
            clean.l,
            clean.u,
            clean.l_box,
            clean.u_box);
    qp.solve();
    CHECK(qp.results.info.status == proxqp::QPSolverOutput::PROXQP_SOLVED);

    qp.update(d.H, d.g, d.A, d.b, d.C, d.l, d.u, d.l_box, d.u_box);
    qp.solve();
    check_non_finite(qp.results.info.status, qp.results.info.iter);

    // the next solve with finite data is not affected
    qp.update(clean.H,
              clean.g,
              clean.A,
              clean.b,
              clean.C,
              clean.l,
              clean.u,
              clean.l_box,
              clean.u_box);
    qp.solve();
    CHECK(qp.results.info.status == proxqp::QPSolverOutput::PROXQP_SOLVED);
  }
}

TEST_CASE("non-finite: sparse, NaN or infinite value in the data")
{
  const Data clean = make_data();
  for (const Poison& p : poisons) {
    if (skipped(p)) {
      continue;
    }
    Data d = clean;
    p.apply(d);
    proxqp::sparse::QP<T, int> qp(n, n_eq, n_in);
    qp.init(sparse_view(clean.H, clean.H),
            clean.g,
            sparse_view(clean.A, clean.A),
            clean.b,
            sparse_view(clean.C, clean.C),
            clean.l,
            clean.u);
    qp.solve();
    CHECK(qp.results.info.status == proxqp::QPSolverOutput::PROXQP_SOLVED);

    qp.update(sparse_view(clean.H, d.H),
              d.g,
              sparse_view(clean.A, d.A),
              d.b,
              sparse_view(clean.C, d.C),
              d.l,
              d.u);
    qp.solve();
    check_non_finite(qp.results.info.status, qp.results.info.iter);

    qp.update(sparse_view(clean.H, clean.H),
              clean.g,
              sparse_view(clean.A, clean.A),
              clean.b,
              sparse_view(clean.C, clean.C),
              clean.l,
              clean.u);
    qp.solve();
    CHECK(qp.results.info.status == proxqp::QPSolverOutput::PROXQP_SOLVED);
  }
}

TEST_CASE("non-finite: NaN in the warm start")
{
  const Data d = make_data();
  Vec x0 = Vec::Zero(n);
  x0(3) = NaN;

  proxqp::dense::QP<T> dense_qp(n, n_eq, n_in, true);
  dense_qp.settings.initial_guess = proxqp::InitialGuessStatus::WARM_START;
  dense_qp.init(d.H, d.g, d.A, d.b, d.C, d.l, d.u, d.l_box, d.u_box);
  dense_qp.solve(x0, nullopt, nullopt);
  check_non_finite(dense_qp.results.info.status, dense_qp.results.info.iter);

  proxqp::sparse::QP<T, int> sparse_qp(n, n_eq, n_in);
  sparse_qp.settings.initial_guess = proxqp::InitialGuessStatus::WARM_START;
  sparse_qp.init(sparse_view(d.H, d.H),
                 d.g,
                 sparse_view(d.A, d.A),
                 d.b,
                 sparse_view(d.C, d.C),
                 d.l,
                 d.u);
  sparse_qp.solve(x0, nullopt, nullopt);
  check_non_finite(sparse_qp.results.info.status,
                   sparse_qp.results.info.iter);
}

TEST_CASE("non-finite: infinite bounds are allowed")
{
  Data d = make_data();
  d.l(0) = -inf;
  d.u(1) = inf;
  d.u_box(2) = inf;

  proxqp::dense::QP<T> dense_qp(n, n_eq, n_in, true);
  dense_qp.init(d.H, d.g, d.A, d.b, d.C, d.l, d.u, d.l_box, d.u_box);
  dense_qp.solve();
  CHECK(dense_qp.results.info.status == proxqp::QPSolverOutput::PROXQP_SOLVED);

  proxqp::sparse::QP<T, int> sparse_qp(n, n_eq, n_in);
  sparse_qp.init(sparse_view(d.H, d.H),
                 d.g,
                 sparse_view(d.A, d.A),
                 d.b,
                 sparse_view(d.C, d.C),
                 d.l,
                 d.u);
  sparse_qp.solve();
  CHECK(sparse_qp.results.info.status == proxqp::QPSolverOutput::PROXQP_SOLVED);
}
