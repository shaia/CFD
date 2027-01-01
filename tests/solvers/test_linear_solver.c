/**
 * Unit Tests for Poisson Solver Abstraction
 *
 * Tests the poisson_solver interface:
 * - Parameter defaults
 * - Solver lifecycle (create, init, destroy)
 * - Jacobi solver (scalar and SIMD)
 * - Red-Black SOR solver (scalar and SIMD)
 * - SOR solver (scalar)
 * - Backend selection
 * - Convergence on simple problems
 * - Convenience API
 *
 * Note: All SIMD backends use runtime CPU detection (AVX2/NEON).
 */

#include "cfd/solvers/poisson_solver.h"
#include "../test_poisson_helpers.h"
#include "cfd/core/memory.h"
#include "unity.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Test grid sizes */
#define TEST_NX 32
#define TEST_NY 32
#define TEST_DX 0.1
#define TEST_DY 0.1

/* Tolerance for floating point comparisons */
#define TOLERANCE 1e-10

void setUp(void) {
    /* Called before each test */
}

void tearDown(void) {
    /* Called after each test */
}

/* ============================================================================
 * HELPER FUNCTIONS
 * ============================================================================ */

/**
 * Allocate and initialize test arrays
 */
static double* create_test_field(size_t nx, size_t ny, double value) {
    double* field = (double*)cfd_calloc(nx * ny, sizeof(double));
    if (field) {
        for (size_t i = 0; i < nx * ny; i++) {
            field[i] = value;
        }
    }
    return field;
}

/**
 * Create RHS for test problem: zero RHS
 * Expected solution: constant (initial guess)
 */
static double* create_zero_rhs(size_t nx, size_t ny) {
    return create_test_field(nx, ny, 0.0);
}

/**
 * Create RHS for test problem: uniform RHS
 * Solution is quadratic in x and y
 */
static double* create_uniform_rhs(size_t nx, size_t ny, double value) {
    return create_test_field(nx, ny, value);
}

/* ============================================================================
 * PARAMETER TESTS
 * ============================================================================ */

void test_params_default(void) {
    poisson_solver_params_t params = poisson_solver_params_default();

    TEST_ASSERT_EQUAL_DOUBLE(1e-6, params.tolerance);
    TEST_ASSERT_EQUAL_DOUBLE(1e-10, params.absolute_tolerance);
    TEST_ASSERT_EQUAL_INT(5000, params.max_iterations);  /* Increased from 1000 for CG on fine grids */
    TEST_ASSERT_EQUAL_DOUBLE(0.0, params.sor.omega);  /* 0 = auto-compute optimal */
    TEST_ASSERT_EQUAL_INT(1, params.check_interval);
    TEST_ASSERT_FALSE(params.verbose);
    TEST_ASSERT_EQUAL_INT(POISSON_PRECOND_NONE, params.krylov.preconditioner);
    /* params_default() memsets and then assigns field by field, so a field it
     * forgets reads as 0 rather than carrying garbage into every solver in the
     * library -- but it should still be defaulted deliberately. */
    TEST_ASSERT_EQUAL_DOUBLE(0.0, params.helmholtz_shift);
}

void test_stats_default(void) {
    poisson_solver_stats_t stats = poisson_solver_stats_default();

    TEST_ASSERT_EQUAL_INT(POISSON_ERROR, stats.status);
    TEST_ASSERT_EQUAL_INT(0, stats.iterations);
    TEST_ASSERT_EQUAL_DOUBLE(0.0, stats.initial_residual);
    TEST_ASSERT_EQUAL_DOUBLE(0.0, stats.final_residual);
    TEST_ASSERT_EQUAL_DOUBLE(0.0, stats.elapsed_time_ms);
}

/* ============================================================================
 * BACKEND SELECTION TESTS
 * ============================================================================ */

void test_backend_scalar_available(void) {
    TEST_ASSERT_TRUE(poisson_solver_backend_available(POISSON_BACKEND_SCALAR));
}

void test_backend_auto_available(void) {
    TEST_ASSERT_TRUE(poisson_solver_backend_available(POISSON_BACKEND_AUTO));
}

void test_backend_set_scalar(void) {
    poisson_solver_backend_t original = poisson_solver_get_backend();

    TEST_ASSERT_TRUE(poisson_solver_set_backend(POISSON_BACKEND_SCALAR));
    TEST_ASSERT_EQUAL_INT(POISSON_BACKEND_SCALAR, poisson_solver_get_backend());
    TEST_ASSERT_EQUAL_STRING("scalar", poisson_solver_get_backend_name());

    /* Restore original */
    poisson_solver_set_backend(original);
}

/* ============================================================================
 * SOLVER LIFECYCLE TESTS
 * ============================================================================ */

void test_create_jacobi_scalar(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_JACOBI, POISSON_BACKEND_SCALAR);

    TEST_ASSERT_NOT_NULL(solver);
    TEST_ASSERT_EQUAL_STRING(POISSON_SOLVER_TYPE_JACOBI_SCALAR, solver->name);
    TEST_ASSERT_EQUAL_INT(POISSON_METHOD_JACOBI, solver->method);
    TEST_ASSERT_EQUAL_INT(POISSON_BACKEND_SCALAR, solver->backend);

    poisson_solver_destroy(solver);
}

void test_create_sor_scalar(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_SOR, POISSON_BACKEND_SCALAR);

    TEST_ASSERT_NOT_NULL(solver);
    TEST_ASSERT_EQUAL_STRING(POISSON_SOLVER_TYPE_SOR_SCALAR, solver->name);
    TEST_ASSERT_EQUAL_INT(POISSON_METHOD_SOR, solver->method);

    poisson_solver_destroy(solver);
}

void test_create_sor_simd(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_SOR, POISSON_BACKEND_SIMD);

    if (!solver) {
        TEST_IGNORE_MESSAGE("SOR SIMD backend not available on this platform");
        return;
    }

    TEST_ASSERT_EQUAL_STRING(POISSON_SOLVER_TYPE_SOR_SIMD, solver->name);
    TEST_ASSERT_EQUAL_INT(POISSON_METHOD_SOR, solver->method);
    TEST_ASSERT_EQUAL_INT(POISSON_BACKEND_SIMD, solver->backend);

    poisson_solver_destroy(solver);
}

void test_create_redblack_scalar(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_REDBLACK_SOR, POISSON_BACKEND_SCALAR);

    TEST_ASSERT_NOT_NULL(solver);
    TEST_ASSERT_EQUAL_STRING(POISSON_SOLVER_TYPE_REDBLACK_SCALAR, solver->name);
    TEST_ASSERT_EQUAL_INT(POISSON_METHOD_REDBLACK_SOR, solver->method);

    poisson_solver_destroy(solver);
}

void test_create_cg_scalar(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);

    TEST_ASSERT_NOT_NULL(solver);
    TEST_ASSERT_EQUAL_STRING(POISSON_SOLVER_TYPE_CG_SCALAR, solver->name);
    TEST_ASSERT_EQUAL_INT(POISSON_METHOD_CG, solver->method);
    TEST_ASSERT_EQUAL_INT(POISSON_BACKEND_SCALAR, solver->backend);

    poisson_solver_destroy(solver);
}

void test_create_with_auto_backend(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_REDBLACK_SOR, POISSON_BACKEND_AUTO);

    TEST_ASSERT_NOT_NULL(solver);
    /* Backend should be SIMD or SCALAR depending on availability */
    TEST_ASSERT_TRUE(
        solver->backend == POISSON_BACKEND_SIMD ||
        solver->backend == POISSON_BACKEND_SCALAR);

    poisson_solver_destroy(solver);
}

void test_init_solver(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_JACOBI, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    cfd_status_t status = poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, NULL);
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(TEST_NX, solver->nx);
    TEST_ASSERT_EQUAL_INT(TEST_NY, solver->ny);
    TEST_ASSERT_EQUAL_DOUBLE(TEST_DX, solver->dx);
    TEST_ASSERT_EQUAL_DOUBLE(TEST_DY, solver->dy);

    poisson_solver_destroy(solver);
}

void test_init_with_custom_params(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_SOR, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.tolerance = 1e-8;
    params.max_iterations = 500;
    params.sor.omega = 1.7;

    cfd_status_t status = poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_DOUBLE(1e-8, solver->params.tolerance);
    TEST_ASSERT_EQUAL_INT(500, solver->params.max_iterations);
    TEST_ASSERT_EQUAL_DOUBLE(1.7, solver->params.sor.omega);

    poisson_solver_destroy(solver);
}

void test_destroy_null_is_safe(void) {
    poisson_solver_destroy(NULL);  /* Should not crash */
    TEST_PASS();
}

/* ============================================================================
 * CONVERGENCE TESTS
 * ============================================================================ */

/**
 * Test convergence on zero RHS (trivial problem)
 * Solution should remain constant (initial guess)
 */
void test_jacobi_converges_zero_rhs(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_JACOBI, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 100;
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* x_temp = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, x_temp, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);
    TEST_ASSERT_TRUE(stats.final_residual < 1e-6);

    cfd_free(x);
    cfd_free(x_temp);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

void test_sor_converges_zero_rhs(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_SOR, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 100;
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

void test_redblack_converges_zero_rhs(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_REDBLACK_SOR, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 100;
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

void test_cg_converges_zero_rhs(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 100;
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);
    TEST_ASSERT_TRUE(stats.final_residual < 1e-6);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

void test_cg_converges_uniform_rhs(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 500;
    params.tolerance = 1e-6;
    solver->apply_bc = hold_walls_at_zero;  /* before init, which reads it */
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_uniform_rhs(TEST_NX, TEST_NY, 1.0);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    /* CG should converge for this problem */
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/**
 * Test that CG scalar and SIMD produce consistent results
 */
void test_cg_scalar_simd_consistency(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }

    /* Create scalar solver */
    poisson_solver_t* scalar_solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(scalar_solver);

    /* Create SIMD solver */
    poisson_solver_t* simd_solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SIMD);
    TEST_ASSERT_NOT_NULL(simd_solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 200;
    params.tolerance = 1e-8;

    scalar_solver->apply_bc = hold_walls_at_zero;  /* before init, which reads it */
    poisson_solver_init(scalar_solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);
    simd_solver->apply_bc = hold_walls_at_zero;  /* before init, which reads it */
    poisson_solver_init(simd_solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    /* Allocate fields */
    double* x_scalar = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* x_simd = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_uniform_rhs(TEST_NX, TEST_NY, 1.0);

    poisson_solver_stats_t stats_scalar = poisson_solver_stats_default();
    poisson_solver_stats_t stats_simd = poisson_solver_stats_default();

    poisson_solver_solve(scalar_solver, x_scalar, NULL, rhs, &stats_scalar);
    poisson_solver_solve(simd_solver, x_simd, NULL, rhs, &stats_simd);

    /* Both should converge */
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats_scalar.status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats_simd.status);

    /* Compare solutions - should be very close */
    double max_diff = 0.0;
    for (size_t j = 1; j < TEST_NY - 1; j++) {
        for (size_t i = 1; i < TEST_NX - 1; i++) {
            size_t idx = j * TEST_NX + i;
            double diff = fabs(x_scalar[idx] - x_simd[idx]);
            if (diff > max_diff) max_diff = diff;
        }
    }

    /* Solutions should match within reasonable tolerance */
    TEST_ASSERT_TRUE(max_diff < 1e-6);

    cfd_free(x_scalar);
    cfd_free(x_simd);
    cfd_free(rhs);
    poisson_solver_destroy(scalar_solver);
    poisson_solver_destroy(simd_solver);
}

/**
 * Test CG with larger grid size
 */
void test_cg_larger_grid(void) {
    const size_t NX = 64;
    const size_t NY = 64;

    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 2000;
    params.tolerance = 1e-6;
    solver->apply_bc = hold_walls_at_zero;  /* before init, which reads it */
    poisson_solver_init(solver, NX, NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(NX, NY, 0.0);
    double* rhs = create_uniform_rhs(NX, NY, 1.0);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    /* Verify solver met its convergence criterion (relative or absolute tolerance) */
    double relative_tol = stats.initial_residual * params.tolerance;
    TEST_ASSERT_TRUE(stats.final_residual < relative_tol ||
                     stats.final_residual < params.absolute_tolerance);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/**
 * Test CG with non-zero initial guess
 */
void test_cg_nonzero_initial_guess(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 500;
    params.tolerance = 1e-6;
    solver->apply_bc = hold_walls_at_zero;  /* before init, which reads it */
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    /* Start with non-zero initial guess */
    double* x = create_test_field(TEST_NX, TEST_NY, 0.5);
    double* rhs = create_uniform_rhs(TEST_NX, TEST_NY, 1.0);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/**
 * Test that CG uses no more iterations than Jacobi on a simple problem.
 * Uses zero RHS where both solvers converge quickly.
 */
void test_cg_no_more_iterations_than_jacobi(void) {
    /* Use zero RHS where both solvers converge very quickly */
    poisson_solver_t* cg_solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    poisson_solver_t* jacobi_solver = poisson_solver_create(
        POISSON_METHOD_JACOBI, POISSON_BACKEND_SCALAR);

    TEST_ASSERT_NOT_NULL(cg_solver);
    TEST_ASSERT_NOT_NULL(jacobi_solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 100;
    params.tolerance = 1e-6;

    poisson_solver_init(cg_solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);
    poisson_solver_init(jacobi_solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x_cg = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* x_jacobi = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* x_temp = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_stats_t stats_cg = poisson_solver_stats_default();
    poisson_solver_stats_t stats_jacobi = poisson_solver_stats_default();

    poisson_solver_solve(cg_solver, x_cg, NULL, rhs, &stats_cg);
    poisson_solver_solve(jacobi_solver, x_jacobi, x_temp, rhs, &stats_jacobi);

    /* Both should converge on this simple problem */
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats_cg.status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats_jacobi.status);

    /* CG should use no more iterations than Jacobi */
    TEST_ASSERT_TRUE(stats_cg.iterations <= stats_jacobi.iterations);

    cfd_free(x_cg);
    cfd_free(x_jacobi);
    cfd_free(x_temp);
    cfd_free(rhs);
    poisson_solver_destroy(cg_solver);
    poisson_solver_destroy(jacobi_solver);
}

/**
 * Test CG with stricter tolerance
 */
void test_cg_tight_tolerance(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 1000;
    params.tolerance = 1e-10;
    params.absolute_tolerance = 1e-12;
    solver->apply_bc = hold_walls_at_zero;  /* before init, which reads it */
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_uniform_rhs(TEST_NX, TEST_NY, 1.0);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    /* Verify solver met its convergence criterion (relative or absolute tolerance) */
    double relative_tol = stats.initial_residual * params.tolerance;
    TEST_ASSERT_TRUE(stats.final_residual < relative_tol ||
                     stats.final_residual < params.absolute_tolerance);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/**
 * Test CG auto backend selection
 */
void test_cg_auto_backend(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_AUTO);

    TEST_ASSERT_NOT_NULL(solver);

    /* Should select SIMD if available, otherwise SCALAR */
    TEST_ASSERT_TRUE(
        solver->backend == POISSON_BACKEND_SIMD ||
        solver->backend == POISSON_BACKEND_SCALAR);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 100;
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/**
 * Test CG reports correct statistics
 *
 * Dirichlet walls are requested explicitly. A uniform RHS has no solution under
 * the default zero-gradient walls: that system is singular with the constants as
 * its nullspace, and a uniform RHS lies entirely inside it, so there would be no
 * residual reduction to report statistics about.
 */
void test_cg_statistics(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 500;
    params.tolerance = 1e-6;
    solver->apply_bc = hold_walls_at_zero;  /* before init, which reads it */
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_uniform_rhs(TEST_NX, TEST_NY, 1.0);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    poisson_solver_solve(solver, x, NULL, rhs, &stats);

    /* Check statistics are reasonable */
    TEST_ASSERT_TRUE(stats.iterations > 0);
    TEST_ASSERT_TRUE(stats.initial_residual > 0.0);
    TEST_ASSERT_TRUE(stats.final_residual >= 0.0);
    TEST_ASSERT_TRUE(stats.final_residual < stats.initial_residual);
    TEST_ASSERT_TRUE(stats.elapsed_time_ms >= 0.0);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/**
 * Test CG SIMD with larger grid
 */
void test_cg_simd_larger_grid(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }

    const size_t NX = 64;
    const size_t NY = 64;

    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SIMD);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 1000;
    params.tolerance = 1e-6;
    solver->apply_bc = hold_walls_at_zero;  /* before init, which reads it */
    poisson_solver_init(solver, NX, NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(NX, NY, 0.0);
    double* rhs = create_uniform_rhs(NX, NY, 1.0);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/* ============================================================================
 * RESIDUAL TESTS
 * ============================================================================ */

void test_compute_residual_zero_rhs(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_JACOBI, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, NULL);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    double residual = poisson_solver_compute_residual(solver, x, rhs);

    /* With x=0 and rhs=0, Laplacian(x) - rhs = 0 */
    TEST_ASSERT_TRUE(residual < TOLERANCE);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/* ============================================================================
 * CONVENIENCE API
 * ============================================================================ */

/**
 * The one-shot solve reports a real status.
 *
 * These cases used to assert `iterations >= 0 || iterations == -1`, which is
 * every possible value, so they could not fail. A zero right-hand side from a
 * zero initial guess has the zero field as its exact solution -- compatible with
 * the singular zero-gradient operator too -- so each of these must converge, and
 * saying so is an assertion with teeth.
 */
static void assert_convenience_solve_converges(poisson_preset_t preset,
                                               poisson_solver_backend_t backend,
                                               int needs_temp) {
    double* p = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* p_temp = needs_temp ? create_test_field(TEST_NX, TEST_NY, 0.0) : NULL;
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_config_t cfg = poisson_solver_config_preset(preset);
    cfg.backend = backend;

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solve(p, p_temp, rhs, TEST_NX, TEST_NY, 1,
                                        TEST_DX, TEST_DY, 0.0, &cfg, &stats);

    if (status == CFD_ERROR_UNSUPPORTED) {
        cfd_free(p);
        cfd_free(p_temp);
        cfd_free(rhs);
        TEST_IGNORE_MESSAGE("backend unavailable");
        return;
    }
    TEST_ASSERT_EQUAL_MESSAGE(CFD_SUCCESS, status, "zero rhs must solve");
    TEST_ASSERT_EQUAL_MESSAGE(POISSON_CONVERGED, stats.status, "zero rhs must converge");

    cfd_free(p);
    cfd_free(p_temp);
    cfd_free(rhs);
}

void test_convenience_solve_smoother(void) {
    assert_convenience_solve_converges(POISSON_PRESET_SMOOTHER, POISSON_BACKEND_SCALAR, 0);
}

void test_convenience_solve_default(void) {
    assert_convenience_solve_converges(POISSON_PRESET_DEFAULT, POISSON_BACKEND_SCALAR, 1);
}

void test_convenience_solve_accurate_simd(void) {
    assert_convenience_solve_converges(POISSON_PRESET_ACCURATE, POISSON_BACKEND_SIMD, 1);
}

/** NULL config means the default preset. */
void test_convenience_solve_null_config(void) {
    double* p = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* p_temp = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    TEST_ASSERT_EQUAL(CFD_SUCCESS,
        poisson_solve(p, p_temp, rhs, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, NULL, NULL));

    cfd_free(p);
    cfd_free(p_temp);
    cfd_free(rhs);
}

/**
 * Neumann-compatible RHS on an n x n grid with spacing h: cos(2*pi*x)cos(2*pi*y)
 * minus its interior mean, zero on the boundary.
 */
static void fill_compatible_rhs(double* rhs, size_t n, double h) {
    const double two_pi = 6.283185307179586;
    double sum = 0.0;
    for (size_t j = 1; j < n - 1; j++) {
        for (size_t i = 1; i < n - 1; i++) {
            sum += cos(two_pi * (double)i * h) * cos(two_pi * (double)j * h);
        }
    }
    double mean = sum / (double)((n - 2) * (n - 2));

    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i < n; i++) {
            int boundary = (i == 0 || j == 0 || i == n - 1 || j == n - 1);
            rhs[j * n + i] = boundary
                ? 0.0 : cos(two_pi * (double)i * h) * cos(two_pi * (double)j * h) - mean;
        }
    }
}

/* ============================================================================
 * DIVERGENCE
 * ============================================================================ */

/**
 * The residual of a field holding a NaN is NaN. A maximum taken with `>` alone
 * skips every NaN, and the field reads as solved.
 */
void test_residual_of_nan_field_is_nan(void) {
    poisson_solver_t* solver = poisson_solver_create(POISSON_METHOD_SOR, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    const size_t n = 9;
    const double h = 1.0 / 8.0;
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(solver, n, n, 1, h, h, 0.0, NULL));

    double* x = create_test_field(n, n, 0.0);
    double* rhs = create_test_field(n, n, 0.0);
    TEST_ASSERT_NOT_NULL(x);
    TEST_ASSERT_NOT_NULL(rhs);
    x[4 * n + 4] = nan("");

    TEST_ASSERT_TRUE(isnan(poisson_solver_compute_residual(solver, x, rhs)));

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/**
 * A solve that blows up stops and says so. Omega 2.5 is outside SOR's convergent
 * range, so the field grows until it overflows.
 */
void test_diverging_solve_reports_divergence(void) {
    poisson_solver_t* solver = poisson_solver_create(POISSON_METHOD_SOR, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    const size_t n = 17;
    const double h = 1.0 / 16.0;

    poisson_solver_params_t params = poisson_solver_params_default();
    params.sor.omega = 2.5;
    params.max_iterations = 20000;
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(solver, n, n, 1, h, h, 0.0, &params));

    double* x = create_test_field(n, n, 0.0);
    double* rhs = create_test_field(n, n, 0.0);
    TEST_ASSERT_NOT_NULL(x);
    TEST_ASSERT_NOT_NULL(rhs);
    fill_compatible_rhs(rhs, n, h);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_ERROR_DIVERGED, status);
    TEST_ASSERT_EQUAL_INT(POISSON_DIVERGED, stats.status);
    TEST_ASSERT_GREATER_THAN_INT(0, stats.iterations);
    TEST_ASSERT_LESS_THAN_INT(params.max_iterations, stats.iterations);
    TEST_ASSERT_FALSE(isfinite(stats.final_residual));

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/**
 * A solve that checks its residual only every check_interval iterations still
 * checks the last one. Here only iteration 0 is scheduled, and the field has long
 * overflowed by the last: the solve must end diverged, not at max_iter with the
 * residual of iteration 0.
 */
void test_divergence_after_last_scheduled_check_is_reported(void) {
    poisson_solver_t* solver = poisson_solver_create(POISSON_METHOD_SOR, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    const size_t n = 17;
    const double h = 1.0 / 16.0;

    poisson_solver_params_t params = poisson_solver_params_default();
    params.sor.omega = 2.5;
    params.max_iterations = 5000;
    params.check_interval = params.max_iterations + 1;
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(solver, n, n, 1, h, h, 0.0, &params));

    double* x = create_test_field(n, n, 0.0);
    double* rhs = create_test_field(n, n, 0.0);
    TEST_ASSERT_NOT_NULL(x);
    TEST_ASSERT_NOT_NULL(rhs);
    fill_compatible_rhs(rhs, n, h);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_ERROR_DIVERGED, status);
    TEST_ASSERT_EQUAL_INT(POISSON_DIVERGED, stats.status);
    TEST_ASSERT_EQUAL_INT(params.max_iterations, stats.iterations);
    TEST_ASSERT_FALSE(isfinite(stats.final_residual));

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/**
 * A solve that starts from a field whose residual is not finite has diverged
 * before its first sweep. A sweep can overwrite the bad value: the lone interior
 * cell of a 3x3x3 zero problem reads only its six zero walls, so Jacobi replaces
 * its NaN with a zero, and without the check the solve would report convergence.
 */
void test_non_finite_initial_residual_reports_divergence(void) {
    const size_t n = 3;
    const double h = 0.5;
    size_t total = n * n * n;
    double* x = (double*)cfd_calloc(total, sizeof(double));
    double* x_temp = (double*)cfd_calloc(total, sizeof(double));
    double* rhs = (double*)cfd_calloc(total, sizeof(double));
    TEST_ASSERT_NOT_NULL(x);
    TEST_ASSERT_NOT_NULL(x_temp);
    TEST_ASSERT_NOT_NULL(rhs);
    x[(1 * n + 1) * n + 1] = nan("");

    poisson_solver_t* solver = poisson_solver_create(POISSON_METHOD_JACOBI, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(solver, n, n, n, h, h, h, NULL));

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, x_temp, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_ERROR_DIVERGED, status);
    TEST_ASSERT_EQUAL_INT(POISSON_DIVERGED, stats.status);
    TEST_ASSERT_EQUAL_INT(0, stats.iterations);
    TEST_ASSERT_FALSE(isfinite(stats.final_residual));

    cfd_free(x);
    cfd_free(x_temp);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/* ============================================================================
 * GAUSS-SEIDEL
 * ============================================================================ */

/**
 * Gauss-Seidel is SOR at omega = 1, whatever params.sor.omega says: given 1.8 it takes
 * the same sweeps to the same field as SOR given 1.
 */
void test_gauss_seidel_is_sor_at_omega_one(void) {
    poisson_solver_t* gs = poisson_solver_create(POISSON_METHOD_GAUSS_SEIDEL, POISSON_BACKEND_SCALAR);
    poisson_solver_t* sor = poisson_solver_create(POISSON_METHOD_SOR, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(gs);
    TEST_ASSERT_NOT_NULL(sor);
    TEST_ASSERT_EQUAL_INT(POISSON_METHOD_GAUSS_SEIDEL, gs->method);

    const size_t n = 17;
    const double h = 1.0 / 16.0;

    poisson_solver_params_t gs_params = poisson_solver_params_default();
    gs_params.tolerance = 1e-8;
    gs_params.sor.omega = 1.8;
    poisson_solver_params_t sor_params = gs_params;
    sor_params.sor.omega = 1.0;
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(gs, n, n, 1, h, h, 0.0, &gs_params));
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(sor, n, n, 1, h, h, 0.0, &sor_params));

    double* x_gs = create_test_field(n, n, 0.0);
    double* x_sor = create_test_field(n, n, 0.0);
    double* rhs = create_test_field(n, n, 0.0);
    TEST_ASSERT_NOT_NULL(x_gs);
    TEST_ASSERT_NOT_NULL(x_sor);
    TEST_ASSERT_NOT_NULL(rhs);
    fill_compatible_rhs(rhs, n, h);

    poisson_solver_stats_t stats_gs = poisson_solver_stats_default();
    poisson_solver_stats_t stats_sor = poisson_solver_stats_default();
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_solve(gs, x_gs, NULL, rhs, &stats_gs));
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_solve(sor, x_sor, NULL, rhs, &stats_sor));

    TEST_ASSERT_GREATER_THAN_INT(0, stats_sor.iterations);
    TEST_ASSERT_EQUAL_INT(stats_sor.iterations, stats_gs.iterations);
    TEST_ASSERT_EQUAL_MEMORY(x_sor, x_gs, n * n * sizeof(double));

    cfd_free(x_gs);
    cfd_free(x_sor);
    cfd_free(rhs);
    poisson_solver_destroy(gs);
    poisson_solver_destroy(sor);
}

/* ============================================================================
 * CONVENIENCE API THREAD SAFETY
 * ============================================================================ */

/**
 * Concurrent callers of the one-shot solve must each reproduce a lone call.
 *
 * This once guarded a cache of one solver instance per preset, which concurrent
 * callers could have shared. That cache is gone and each call now builds its own
 * solver, so what remains under test is that nothing else in the library holds
 * mutable state across a solve -- which is worth pinning, since the alternative
 * fails only under load and only sometimes. Callers alternate between two grid
 * sizes so solvers of different shapes are being built and destroyed at once.
 */
void test_poisson_solve_concurrent_callers(void) {
#ifndef _OPENMP
    TEST_IGNORE_MESSAGE("Built without OpenMP: no concurrent callers to run");
#else
    enum { SIZES = 2, CALLERS = 4, ROUNDS = 25 };
    static const size_t sizes[SIZES] = { 33, 17 };

    poisson_solver_config_t cfg = poisson_solver_config_preset(POISSON_PRESET_DEFAULT);
    cfg.backend = POISSON_BACKEND_SCALAR;

    double* rhs[SIZES];
    double* p_ref[SIZES];
    int iters_ref[SIZES];
    for (int s = 0; s < SIZES; s++) {
        size_t n = sizes[s];
        double h = 1.0 / (double)(n - 1);
        rhs[s] = (double*)cfd_calloc(n * n, sizeof(double));
        p_ref[s] = (double*)cfd_calloc(n * n, sizeof(double));
        TEST_ASSERT_NOT_NULL(rhs[s]);
        TEST_ASSERT_NOT_NULL(p_ref[s]);
        fill_compatible_rhs(rhs[s], n, h);
        poisson_solver_stats_t ref_stats = poisson_solver_stats_default();
        TEST_ASSERT_EQUAL(CFD_SUCCESS,
            poisson_solve(p_ref[s], NULL, rhs[s], n, n, 1, h, h, 0.0, &cfg, &ref_stats));
        iters_ref[s] = ref_stats.iterations;
        TEST_ASSERT_GREATER_THAN_INT(0, iters_ref[s]);
    }

    double* p[CALLERS];
    for (int c = 0; c < CALLERS; c++) {
        p[c] = (double*)cfd_calloc(sizes[0] * sizes[0], sizeof(double));
        TEST_ASSERT_NOT_NULL(p[c]);
    }

    int mismatches = 0;
    for (int round = 0; round < ROUNDS; round++) {
        int c;
#pragma omp parallel for num_threads(CALLERS) schedule(static, 1) reduction(+:mismatches)
        for (c = 0; c < CALLERS; c++) {
            int s = (c + round) % SIZES;
            size_t n = sizes[s];
            double h = 1.0 / (double)(n - 1);
            memset(p[c], 0, n * n * sizeof(double));
            poisson_solver_stats_t st = poisson_solver_stats_default();
            cfd_status_t rc =
                poisson_solve(p[c], NULL, rhs[s], n, n, 1, h, h, 0.0, &cfg, &st);
            if (rc != CFD_SUCCESS || st.iterations != iters_ref[s]
                || memcmp(p[c], p_ref[s], n * n * sizeof(double)) != 0) {
                mismatches++;
            }
        }
    }

    for (int c = 0; c < CALLERS; c++) {
        cfd_free(p[c]);
    }
    for (int s = 0; s < SIZES; s++) {
        cfd_free(rhs[s]);
        cfd_free(p_ref[s]);
    }
    TEST_ASSERT_EQUAL_INT(0, mismatches);
#endif
}

/* ============================================================================
 * SOLVE LOOP STATISTICS
 * ============================================================================ */

/**
 * A solve that exhausts max_iterations reports exactly the iterations it ran.
 * Jacobi has no custom solve, so this runs poisson_solver_solve_common.
 */
void test_solve_common_max_iter_reports_iterations_run(void) {
    const size_t n = 17;
    const int max_iterations = 3;
    double h = 1.0 / (double)(n - 1);
    double* x = (double*)cfd_calloc(n * n, sizeof(double));
    double* x_temp = (double*)cfd_calloc(n * n, sizeof(double));
    double* rhs = (double*)cfd_calloc(n * n, sizeof(double));
    TEST_ASSERT_NOT_NULL(x);
    TEST_ASSERT_NOT_NULL(x_temp);
    TEST_ASSERT_NOT_NULL(rhs);
    fill_compatible_rhs(rhs, n, h);

    poisson_solver_t* solver = poisson_solver_create(POISSON_METHOD_JACOBI,
                                                     POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);
    TEST_ASSERT_NULL_MESSAGE(solver->solve, "Jacobi must use the common solve loop");

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = max_iterations;
    cfd_status_t init_status = poisson_solver_init(solver, n, n, 1, h, h, 0.0, &params);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = CFD_ERROR;
    if (init_status == CFD_SUCCESS) {
        status = poisson_solver_solve(solver, x, x_temp, rhs, &stats);
    }
    poisson_solver_destroy(solver);
    cfd_free(x);
    cfd_free(x_temp);
    cfd_free(rhs);

    TEST_ASSERT_EQUAL(CFD_SUCCESS, init_status);
    TEST_ASSERT_EQUAL(CFD_ERROR_MAX_ITER, status);
    TEST_ASSERT_EQUAL(POISSON_MAX_ITER, stats.status);
    TEST_ASSERT_EQUAL_INT(max_iterations, stats.iterations);
}

/* ============================================================================
 * SIMD BACKEND TESTS (if available)
 * ============================================================================ */

void test_jacobi_simd_if_available(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }

    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_JACOBI, POISSON_BACKEND_SIMD);
    TEST_ASSERT_NOT_NULL(solver);
    TEST_ASSERT_EQUAL_INT(POISSON_BACKEND_SIMD, solver->backend);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 100;
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* x_temp = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, x_temp, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    cfd_free(x);
    cfd_free(x_temp);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

void test_redblack_simd_if_available(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }

    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_REDBLACK_SOR, POISSON_BACKEND_SIMD);
    TEST_ASSERT_NOT_NULL(solver);
    TEST_ASSERT_EQUAL_INT(POISSON_BACKEND_SIMD, solver->backend);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 100;
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

void test_redblack_simd_converges_compatible_rhs(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }

    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_REDBLACK_SOR, POISSON_BACKEND_SIMD);
    TEST_ASSERT_NOT_NULL(solver);

    /* A cosine right-hand side with zero interior mean: solvable with the default
     * zero-gradient walls, and far enough from zero that the solve has to sweep.
     * A zero right-hand side from a zero guess converges before the first sweep. */
    const size_t n = 17;
    const double h = 1.0 / 16.0;

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 2000;
    params.tolerance = 1e-8;
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(solver, n, n, 1, h, h, 0.0, &params));

    double* x = create_test_field(n, n, 0.0);
    double* rhs = create_test_field(n, n, 0.0);
    TEST_ASSERT_NOT_NULL(x);
    TEST_ASSERT_NOT_NULL(rhs);
    fill_compatible_rhs(rhs, n, h);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);
    TEST_ASSERT_GREATER_THAN_INT(0, stats.iterations);
    TEST_ASSERT_LESS_THAN_INT(params.max_iterations, stats.iterations);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

void test_redblack_simd_scalar_consistency(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }

    poisson_solver_t* scalar_solver = poisson_solver_create(
        POISSON_METHOD_REDBLACK_SOR, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(scalar_solver);
    poisson_solver_t* simd_solver = poisson_solver_create(
        POISSON_METHOD_REDBLACK_SOR, POISSON_BACKEND_SIMD);
    TEST_ASSERT_NOT_NULL(simd_solver);

    /* The same compatible problem on both backends, so the solve sweeps and the
     * SIMD gather/scatter has to land where the scalar reference does */
    const size_t n = 17;
    const double h = 1.0 / 16.0;

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 2000;
    params.tolerance = 1e-8;
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(scalar_solver, n, n, 1, h, h, 0.0, &params));
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(simd_solver, n, n, 1, h, h, 0.0, &params));

    double* x_scalar = create_test_field(n, n, 0.0);
    double* x_simd = create_test_field(n, n, 0.0);
    double* rhs = create_test_field(n, n, 0.0);
    TEST_ASSERT_NOT_NULL(x_scalar);
    TEST_ASSERT_NOT_NULL(x_simd);
    TEST_ASSERT_NOT_NULL(rhs);
    fill_compatible_rhs(rhs, n, h);

    poisson_solver_stats_t stats_scalar = poisson_solver_stats_default();
    poisson_solver_stats_t stats_simd = poisson_solver_stats_default();

    cfd_status_t status_scalar = poisson_solver_solve(scalar_solver, x_scalar, NULL, rhs, &stats_scalar);
    cfd_status_t status_simd = poisson_solver_solve(simd_solver, x_simd, NULL, rhs, &stats_simd);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status_scalar);
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status_simd);
    TEST_ASSERT_GREATER_THAN_INT(0, stats_scalar.iterations);
    /* The SIMD kernel scales by 1/h^2 where the scalar one divides by h^2, so the
     * two can round apart by a sweep */
    TEST_ASSERT_INT_WITHIN(1, stats_scalar.iterations, stats_simd.iterations);

    double max_diff = 0.0;
    for (size_t i = 0; i < n * n; i++) {
        double diff = fabs(x_simd[i] - x_scalar[i]);
        if (diff > max_diff) max_diff = diff;
    }
    TEST_ASSERT_DOUBLE_WITHIN(1e-9, 0.0, max_diff);

    cfd_free(x_scalar);
    cfd_free(x_simd);
    cfd_free(rhs);
    poisson_solver_destroy(scalar_solver);
    poisson_solver_destroy(simd_solver);
}

/**
 * SIMD SOR is the scalar SOR sweep: the same cells read the same neighbours in the
 * same order, so forty sweeps from the same start reach the same field up to rounding.
 * A block scheme that reads a stale left neighbour inside each block is a different
 * iteration and leaves this within a sweep or two. 19 points a side puts full blocks
 * and a remainder in every row. With nz > 1 each interior plane gets the 2D
 * right-hand side scaled by k + 1, so the planes differ.
 */
static void assert_sor_simd_sweeps_like_scalar(size_t nz, const char* failure) {
    poisson_solver_t* scalar_solver = poisson_solver_create(POISSON_METHOD_SOR, POISSON_BACKEND_SCALAR);
    poisson_solver_t* simd_solver = poisson_solver_create(POISSON_METHOD_SOR, POISSON_BACKEND_SIMD);
    TEST_ASSERT_NOT_NULL(scalar_solver);
    TEST_ASSERT_NOT_NULL(simd_solver);

    const size_t n = 19;
    const double h = 1.0 / 18.0;
    const double dz = (nz > 1) ? h : 0.0;
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(scalar_solver, n, n, nz, h, h, dz, NULL));
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(simd_solver, n, n, nz, h, h, dz, NULL));

    size_t plane = n * n;
    size_t total = plane * nz;
    double* x_scalar = (double*)cfd_calloc(total, sizeof(double));
    double* x_simd = (double*)cfd_calloc(total, sizeof(double));
    double* rhs = (double*)cfd_calloc(total, sizeof(double));
    TEST_ASSERT_NOT_NULL(x_scalar);
    TEST_ASSERT_NOT_NULL(x_simd);
    TEST_ASSERT_NOT_NULL(rhs);
    size_t k_first = (nz > 1) ? 1 : 0;
    size_t k_end = (nz > 1) ? nz - 1 : 1;
    for (size_t k = k_first; k < k_end; k++) {
        fill_compatible_rhs(rhs + k * plane, n, h);
        for (size_t i = 0; i < plane; i++) {
            rhs[k * plane + i] *= (double)(k + 1);
        }
    }

    for (int sweep = 0; sweep < 40; sweep++) {
        TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_iterate(scalar_solver, x_scalar, NULL, rhs, NULL));
        TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_iterate(simd_solver, x_simd, NULL, rhs, NULL));
    }

    double max_diff = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < total; i++) {
        double diff = fabs(x_simd[i] - x_scalar[i]);
        if (diff > max_diff || isnan(diff)) max_diff = diff;
        if (fabs(x_scalar[i]) > max_abs) max_abs = fabs(x_scalar[i]);
    }
    TEST_ASSERT_TRUE_MESSAGE(max_abs > 1e-6, "forty sweeps did not move the field");
    TEST_ASSERT_TRUE_MESSAGE(max_diff <= 1e-10 * max_abs, failure);

    cfd_free(x_scalar);
    cfd_free(x_simd);
    cfd_free(rhs);
    poisson_solver_destroy(scalar_solver);
    poisson_solver_destroy(simd_solver);
}

void test_sor_simd_matches_scalar_sweep_for_sweep(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }
    assert_sor_simd_sweeps_like_scalar(1, "SIMD SOR is not sweeping like scalar SOR");
}

/**
 * The same in 3D, where the sweep also reads the z-neighbours and scales the step
 * beside the z-walls: nz = 3 has one interior plane touching both z-walls, and
 * nz = 5 a plane beside each wall and one between them.
 */
void test_sor_simd_matches_scalar_sweep_for_sweep_3d(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }
    assert_sor_simd_sweeps_like_scalar(3, "SIMD SOR is not sweeping like scalar SOR, nz = 3");
    assert_sor_simd_sweeps_like_scalar(5, "SIMD SOR is not sweeping like scalar SOR, nz = 5");
}

/**
 * At its automatic omega SIMD SOR converges, and in the scalar solver's number of
 * sweeps. 33 points a side: 31 interior cells, seven blocks of four and three over.
 */
void test_sor_simd_converges_like_scalar(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }

    poisson_solver_t* scalar_solver = poisson_solver_create(POISSON_METHOD_SOR, POISSON_BACKEND_SCALAR);
    poisson_solver_t* simd_solver = poisson_solver_create(POISSON_METHOD_SOR, POISSON_BACKEND_SIMD);
    TEST_ASSERT_NOT_NULL(scalar_solver);
    TEST_ASSERT_NOT_NULL(simd_solver);

    const size_t n = 33;
    const double h = 1.0 / 32.0;

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 5000;
    params.tolerance = 1e-8;
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(scalar_solver, n, n, 1, h, h, 0.0, &params));
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(simd_solver, n, n, 1, h, h, 0.0, &params));

    double* x_scalar = create_test_field(n, n, 0.0);
    double* x_simd = create_test_field(n, n, 0.0);
    double* rhs = create_test_field(n, n, 0.0);
    TEST_ASSERT_NOT_NULL(x_scalar);
    TEST_ASSERT_NOT_NULL(x_simd);
    TEST_ASSERT_NOT_NULL(rhs);
    fill_compatible_rhs(rhs, n, h);

    poisson_solver_stats_t stats_scalar = poisson_solver_stats_default();
    poisson_solver_stats_t stats_simd = poisson_solver_stats_default();
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_solve(scalar_solver, x_scalar, NULL, rhs, &stats_scalar));
    cfd_status_t status_simd = poisson_solver_solve(simd_solver, x_simd, NULL, rhs, &stats_simd);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status_simd);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats_simd.status);
    TEST_ASSERT_INT_WITHIN(1, stats_scalar.iterations, stats_simd.iterations);

    cfd_free(x_scalar);
    cfd_free(x_simd);
    cfd_free(rhs);
    poisson_solver_destroy(scalar_solver);
    poisson_solver_destroy(simd_solver);
}

void test_cg_simd_if_available(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }

    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SIMD);
    TEST_ASSERT_NOT_NULL(solver);
    TEST_ASSERT_EQUAL_INT(POISSON_BACKEND_SIMD, solver->backend);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 100;
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

void test_cg_simd_converges_uniform_rhs(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }

    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SIMD);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 500;
    params.tolerance = 1e-6;
    solver->apply_bc = hold_walls_at_zero;  /* before init, which reads it */
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_uniform_rhs(TEST_NX, TEST_NY, 1.0);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    cfd_status_t status = poisson_solver_solve(solver, x, NULL, rhs, &stats);

    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, status);
    TEST_ASSERT_EQUAL_INT(POISSON_CONVERGED, stats.status);

    cfd_free(x);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/*
 * sin(pi*x)sin(pi*y) minus its interior mean, zero on the boundary: the
 * sinusoidal problem made solvable with the default zero-gradient walls.
 */
static void fill_sinusoidal_compatible_rhs(double* rhs, size_t n, double h) {
    const double pi = 3.141592653589793;
    double sum = 0.0;
    for (size_t j = 1; j < n - 1; j++) {
        for (size_t i = 1; i < n - 1; i++) {
            sum += sin(pi * (double)i * h) * sin(pi * (double)j * h);
        }
    }
    double mean = sum / (double)((n - 2) * (n - 2));

    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i < n; i++) {
            int boundary = (i == 0 || j == 0 || i == n - 1 || j == n - 1);
            rhs[j * n + i] = boundary
                ? 0.0 : sin(pi * (double)i * h) * sin(pi * (double)j * h) - mean;
        }
    }
}

/* Solve the sinusoidal problem on one backend; returns the stats, leaves x. */
static poisson_solver_stats_t solve_sinusoidal(poisson_solver_method_t method,
                                               poisson_solver_backend_t backend,
                                               double* x, const double* rhs,
                                               size_t n, double h) {
    poisson_solver_t* solver = poisson_solver_create(method, backend);
    TEST_ASSERT_NOT_NULL(solver);
    poisson_solver_params_t params = poisson_solver_params_default();
    params.tolerance = 1e-10;
    params.max_iterations = 100000;
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_init(solver, n, n, 1, h, h, 0.0, &params));
    double* x_temp = create_test_field(n, n, 0.0); /* Jacobi requires it */
    TEST_ASSERT_NOT_NULL(x_temp);
    memset(x, 0, n * n * sizeof(double));
    poisson_solver_stats_t stats = poisson_solver_stats_default();
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, poisson_solver_solve(solver, x, x_temp, rhs, &stats));
    cfd_free(x_temp);
    poisson_solver_destroy(solver);
    return stats;
}

/*
 * Every SIMD Poisson method reaches a strict tolerance on the sinusoidal
 * problem, in about the iterations scalar takes, with the same solution.
 * docs/technical-notes/simd-optimization-analysis.md once recorded the SIMD
 * solvers stopping at their iteration cap here; that problem had a nonzero mean
 * under zero-gradient walls, so no solver of either backend could converge.
 */
void test_simd_matches_scalar_on_sinusoidal_rhs(void) {
    if (!poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        TEST_IGNORE_MESSAGE("SIMD backend not available");
        return;
    }

    static const poisson_solver_method_t methods[] = {
        POISSON_METHOD_JACOBI, POISSON_METHOD_GAUSS_SEIDEL, POISSON_METHOD_SOR,
        POISSON_METHOD_REDBLACK_SOR, POISSON_METHOD_CG, POISSON_METHOD_BICGSTAB,
        POISSON_METHOD_GMRES,
    };
    const size_t n = 33;
    const double h = 1.0 / 32.0;

    double* rhs = create_test_field(n, n, 0.0);
    double* x_scalar = create_test_field(n, n, 0.0);
    double* x_simd = create_test_field(n, n, 0.0);
    TEST_ASSERT_NOT_NULL(rhs);
    TEST_ASSERT_NOT_NULL(x_scalar);
    TEST_ASSERT_NOT_NULL(x_simd);
    fill_sinusoidal_compatible_rhs(rhs, n, h);

    for (size_t m = 0; m < sizeof(methods) / sizeof(methods[0]); m++) {
        char msg[96];
        snprintf(msg, sizeof(msg), "method %d", (int)methods[m]);

        poisson_solver_stats_t scalar =
            solve_sinusoidal(methods[m], POISSON_BACKEND_SCALAR, x_scalar, rhs, n, h);
        poisson_solver_stats_t simd =
            solve_sinusoidal(methods[m], POISSON_BACKEND_SIMD, x_simd, rhs, n, h);

        TEST_ASSERT_EQUAL_INT_MESSAGE(POISSON_CONVERGED, scalar.status, msg);
        TEST_ASSERT_EQUAL_INT_MESSAGE(POISSON_CONVERGED, simd.status, msg);

        /* Summation order differs between the backends, so the stopping test can
         * trip a few iterations apart (BiCGSTAB is the most sensitive): allow 20%. */
        int slack = scalar.iterations / 5 + 2;
        TEST_ASSERT_INT_WITHIN_MESSAGE(slack, scalar.iterations, simd.iterations, msg);

        /* Zero-gradient walls fix the solution only up to a constant. */
        double mean_scalar = 0.0, mean_simd = 0.0;
        for (size_t j = 1; j < n - 1; j++) {
            for (size_t i = 1; i < n - 1; i++) {
                mean_scalar += x_scalar[j * n + i];
                mean_simd += x_simd[j * n + i];
            }
        }
        mean_scalar /= (double)((n - 2) * (n - 2));
        mean_simd /= (double)((n - 2) * (n - 2));
        for (size_t j = 1; j < n - 1; j++) {
            for (size_t i = 1; i < n - 1; i++) {
                TEST_ASSERT_DOUBLE_WITHIN_MESSAGE(1e-8, x_scalar[j * n + i] - mean_scalar,
                                                  x_simd[j * n + i] - mean_simd, msg);
            }
        }
    }

    cfd_free(rhs);
    cfd_free(x_scalar);
    cfd_free(x_simd);
}

/* ============================================================================
 * STATISTICS TESTS
 * ============================================================================ */

void test_stats_timing(void) {
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_JACOBI, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);

    poisson_solver_params_t params = poisson_solver_params_default();
    params.max_iterations = 50;
    poisson_solver_init(solver, TEST_NX, TEST_NY, 1, TEST_DX, TEST_DY, 0.0, &params);

    double* x = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* x_temp = create_test_field(TEST_NX, TEST_NY, 0.0);
    double* rhs = create_zero_rhs(TEST_NX, TEST_NY);

    poisson_solver_stats_t stats = poisson_solver_stats_default();
    poisson_solver_solve(solver, x, x_temp, rhs, &stats);

    /* Timing should be positive */
    TEST_ASSERT_TRUE(stats.elapsed_time_ms >= 0.0);

    cfd_free(x);
    cfd_free(x_temp);
    cfd_free(rhs);
    poisson_solver_destroy(solver);
}

/* ============================================================================
 * BACKEND AVAILABILITY DIAGNOSTICS
 * ============================================================================ */

void test_simd_backend_diagnostic(void) {
    printf("\n");
    printf("=== SIMD Backend Diagnostic ===\n");
    printf("SIMD backend available: %s\n",
           poisson_solver_backend_available(POISSON_BACKEND_SIMD) ? "YES" : "NO");
    printf("SIMD architecture: %s\n", poisson_solver_get_simd_arch_name());
    printf("Current backend: %s\n", poisson_solver_get_backend_name());

    if (poisson_solver_backend_available(POISSON_BACKEND_SIMD)) {
        poisson_solver_t* solver = poisson_solver_create(
            POISSON_METHOD_JACOBI, POISSON_BACKEND_SIMD);
        if (solver) {
            printf("SIMD Jacobi solver name: %s\n", solver->name);
            printf("SIMD Jacobi solver description: %s\n", solver->description);
            poisson_solver_destroy(solver);
        }

        solver = poisson_solver_create(
            POISSON_METHOD_REDBLACK_SOR, POISSON_BACKEND_SIMD);
        if (solver) {
            printf("SIMD Red-Black solver name: %s\n", solver->name);
            printf("SIMD Red-Black solver description: %s\n", solver->description);
            poisson_solver_destroy(solver);
        }
    }
    printf("===================================\n\n");
    TEST_PASS();
}

void test_omp_backend_diagnostic(void) {
    printf("\n");
    printf("=== OMP Backend Diagnostic ===\n");
    printf("OMP backend available: %s\n",
           poisson_solver_backend_available(POISSON_BACKEND_OMP) ? "YES" : "NO");

    if (poisson_solver_backend_available(POISSON_BACKEND_OMP)) {
        poisson_solver_t* solver = poisson_solver_create(
            POISSON_METHOD_REDBLACK_SOR, POISSON_BACKEND_OMP);
        if (solver) {
            printf("OMP Red-Black solver name: %s\n", solver->name);
            printf("OMP Red-Black solver description: %s\n", solver->description);
            poisson_solver_destroy(solver);
        }
    }
    printf("==============================\n\n");
    TEST_PASS();
}

/* ============================================================================
 * NULL GUARD / EDGE CASE TESTS
 * ============================================================================ */

void test_poisson_create_invalid_method(void) {
    /* Unknown method enum — factory should return NULL */
    poisson_solver_t* solver = poisson_solver_create(
        (poisson_solver_method_t)999, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NULL(solver);
}

void test_poisson_init_null_solver(void) {
    /* linear_solver.c:231 — guard: if (!solver) return CFD_ERROR_INVALID */
    cfd_status_t st = poisson_solver_init(NULL, 8, 8, 1, 0.1, 0.1, 0.0, NULL);
    TEST_ASSERT_EQUAL_INT(CFD_ERROR_INVALID, st);
}

void test_poisson_init_nx_too_small(void) {
    /* linear_solver.c:238 — guard: nx < 3 => CFD_ERROR_INVALID */
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);
    cfd_status_t st = poisson_solver_init(solver, 2, 8, 1, 0.1, 0.1, 0.0, NULL);
    TEST_ASSERT_EQUAL_INT(CFD_ERROR_INVALID, st);
    poisson_solver_destroy(solver);
}

void test_poisson_init_ny_too_small(void) {
    /* linear_solver.c:238 — guard: ny < 3 => CFD_ERROR_INVALID */
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);
    cfd_status_t st = poisson_solver_init(solver, 8, 2, 1, 0.1, 0.1, 0.0, NULL);
    TEST_ASSERT_EQUAL_INT(CFD_ERROR_INVALID, st);
    poisson_solver_destroy(solver);
}

void test_poisson_init_nz_degenerate(void) {
    /* linear_solver.c:238 — guard: nz>1 && nz<3 => CFD_ERROR_INVALID (nz=2 has no interior) */
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);
    cfd_status_t st = poisson_solver_init(solver, 8, 8, 2, 0.1, 0.1, 0.1, NULL);
    TEST_ASSERT_EQUAL_INT(CFD_ERROR_INVALID, st);
    poisson_solver_destroy(solver);
}

void test_poisson_init_rejects_oversized_grid(void) {
    /* Solvers whose primitives loop over int bounds must reject nx/ny above
     * INT_MAX (poisson_solver_size_to_int returns 0, emptying every loop so a
     * zero residual reads as convergence) and grids whose nx*ny*nz wraps size_t,
     * with CFD_ERROR_LIMIT_EXCEEDED at init before allocating. */
    const struct {
        poisson_solver_method_t method;
        poisson_solver_backend_t backend;
    } solvers[] = {
        { POISSON_METHOD_CG, POISSON_BACKEND_OMP },
        { POISSON_METHOD_JACOBI, POISSON_BACKEND_OMP },
        { POISSON_METHOD_BICGSTAB, POISSON_BACKEND_OMP },
        { POISSON_METHOD_BICGSTAB, POISSON_BACKEND_SIMD },
    };
    const size_t dims[][3] = {
        { (size_t)INT_MAX + 1, 3, 1 },
        { 3, (size_t)INT_MAX + 1, 1 },
        { 3, 3, SIZE_MAX / 9 + 1 },
    };

    int checked = 0;
    for (size_t s = 0; s < sizeof(solvers) / sizeof(solvers[0]); s++) {
        if (!poisson_solver_backend_available(solvers[s].backend)) {
            continue;  /* backend not built or not supported by this CPU */
        }
        checked++;
        for (size_t d = 0; d < sizeof(dims) / sizeof(dims[0]); d++) {
            poisson_solver_t* solver = poisson_solver_create(solvers[s].method,
                                                             solvers[s].backend);
            TEST_ASSERT_NOT_NULL_MESSAGE(solver, "Backend available but solver creation failed");
            cfd_status_t st = poisson_solver_init(solver, dims[d][0], dims[d][1], dims[d][2],
                                                  0.1, 0.1, 0.1, NULL);
            const char* name = solver->name;
            poisson_solver_destroy(solver);
            TEST_ASSERT_EQUAL_INT_MESSAGE(CFD_ERROR_LIMIT_EXCEEDED, st, name);
        }
    }
    if (checked == 0) {
        TEST_IGNORE_MESSAGE("Neither OMP nor SIMD backend available");
    }
}

void test_multigrid_init_rejects_oversized_grid(void) {
    /* Every multigrid backend must reject nx or ny above INT_MAX with
     * CFD_ERROR_LIMIT_EXCEEDED before allocating any level, whether or not the
     * dims are 2^k+1: the size check runs before the shape check, which would
     * report CFD_ERROR_INVALID for nx = 2^31 or for ny = 10. */
    const poisson_solver_backend_t backends[] = {
        POISSON_BACKEND_SCALAR,
        POISSON_BACKEND_OMP,
    };
    const size_t dims[][3] = {
        { (size_t)INT_MAX + 2, 3, 1 },
        { 3, (size_t)INT_MAX + 2, 1 },
        { (size_t)INT_MAX + 1, 3, 1 },
        { (size_t)INT_MAX + 2, 10, 1 },
    };

    for (size_t b = 0; b < sizeof(backends) / sizeof(backends[0]); b++) {
        if (!poisson_solver_backend_available(backends[b])) {
            continue;  /* OMP not built */
        }
        for (size_t d = 0; d < sizeof(dims) / sizeof(dims[0]); d++) {
            poisson_solver_t* solver = poisson_solver_create(POISSON_METHOD_MULTIGRID,
                                                             backends[b]);
            TEST_ASSERT_NOT_NULL_MESSAGE(solver, "Backend available but multigrid creation failed");
            cfd_status_t st = poisson_solver_init(solver, dims[d][0], dims[d][1], dims[d][2],
                                                  0.1, 0.1, 0.0, NULL);
            const char* name = solver->name;
            poisson_solver_destroy(solver);
            TEST_ASSERT_EQUAL_INT_MESSAGE(CFD_ERROR_LIMIT_EXCEEDED, st, name);
        }
    }
}

void test_poisson_compute_residual_null_solver(void) {
    /* linear_solver.c:289 — guard: if (!solver || !x || !rhs) return -1.0 */
    double dummy[4] = {0.0, 0.0, 0.0, 0.0};
    double result = poisson_solver_compute_residual(NULL, dummy, dummy);
    TEST_ASSERT_DOUBLE_WITHIN(1e-15, -1.0, result);
}

void test_poisson_compute_residual_null_arrays(void) {
    /* linear_solver.c:289 — NULL x or rhs returns -1.0 before accessing solver fields */
    poisson_solver_t* solver = poisson_solver_create(
        POISSON_METHOD_CG, POISSON_BACKEND_SCALAR);
    TEST_ASSERT_NOT_NULL(solver);
    cfd_status_t st = poisson_solver_init(solver, 8, 8, 1, 0.1, 0.1, 0.0, NULL);
    TEST_ASSERT_EQUAL_INT(CFD_SUCCESS, st);

    double dummy[64] = {0};
    TEST_ASSERT_DOUBLE_WITHIN(1e-15, -1.0, poisson_solver_compute_residual(solver, NULL, dummy));
    TEST_ASSERT_DOUBLE_WITHIN(1e-15, -1.0, poisson_solver_compute_residual(solver, dummy, NULL));

    poisson_solver_destroy(solver);
}

void test_poisson_apply_bc_null(void) {
    /* linear_solver.c:332 — guard: if (!solver || !x) return */
    poisson_solver_apply_bc(NULL, NULL);
    TEST_PASS();
}

/* ============================================================================
 * TEST RUNNER
 * ============================================================================ */

int main(void) {
    UNITY_BEGIN();

    /* Backend diagnostics (run first to show availability) */
    RUN_TEST(test_simd_backend_diagnostic);
    RUN_TEST(test_omp_backend_diagnostic);

    /* Parameter tests */
    RUN_TEST(test_params_default);
    RUN_TEST(test_stats_default);

    /* Backend tests */
    RUN_TEST(test_backend_scalar_available);
    RUN_TEST(test_backend_auto_available);
    RUN_TEST(test_backend_set_scalar);

    /* Lifecycle tests */
    RUN_TEST(test_create_jacobi_scalar);
    RUN_TEST(test_create_sor_scalar);
    RUN_TEST(test_create_sor_simd);
    RUN_TEST(test_create_redblack_scalar);
    RUN_TEST(test_create_cg_scalar);
    RUN_TEST(test_create_with_auto_backend);
    RUN_TEST(test_init_solver);
    RUN_TEST(test_init_with_custom_params);
    RUN_TEST(test_destroy_null_is_safe);

    /* Convergence tests */
    RUN_TEST(test_jacobi_converges_zero_rhs);
    RUN_TEST(test_sor_converges_zero_rhs);
    RUN_TEST(test_redblack_converges_zero_rhs);
    RUN_TEST(test_cg_converges_zero_rhs);
    RUN_TEST(test_cg_converges_uniform_rhs);
    RUN_TEST(test_gauss_seidel_is_sor_at_omega_one);

    /* CG advanced tests */
    RUN_TEST(test_cg_scalar_simd_consistency);
    RUN_TEST(test_cg_larger_grid);
    RUN_TEST(test_cg_nonzero_initial_guess);
    RUN_TEST(test_cg_no_more_iterations_than_jacobi);
    RUN_TEST(test_cg_tight_tolerance);
    RUN_TEST(test_cg_auto_backend);
    RUN_TEST(test_cg_statistics);
    RUN_TEST(test_cg_simd_larger_grid);

    /* Residual tests */
    RUN_TEST(test_compute_residual_zero_rhs);
    RUN_TEST(test_residual_of_nan_field_is_nan);

    /* Legacy API tests */
    RUN_TEST(test_convenience_solve_smoother);
    RUN_TEST(test_convenience_solve_default);
    RUN_TEST(test_convenience_solve_accurate_simd);
    RUN_TEST(test_convenience_solve_null_config);
    RUN_TEST(test_poisson_solve_concurrent_callers);

    /* SIMD tests */
    RUN_TEST(test_jacobi_simd_if_available);
    RUN_TEST(test_redblack_simd_if_available);
    RUN_TEST(test_redblack_simd_converges_compatible_rhs);
    RUN_TEST(test_redblack_simd_scalar_consistency);
    RUN_TEST(test_sor_simd_matches_scalar_sweep_for_sweep);
    RUN_TEST(test_sor_simd_matches_scalar_sweep_for_sweep_3d);
    RUN_TEST(test_sor_simd_converges_like_scalar);
    RUN_TEST(test_cg_simd_if_available);
    RUN_TEST(test_cg_simd_converges_uniform_rhs);
    RUN_TEST(test_simd_matches_scalar_on_sinusoidal_rhs);

    /* Statistics tests */
    RUN_TEST(test_stats_timing);
    RUN_TEST(test_solve_common_max_iter_reports_iterations_run);
    RUN_TEST(test_diverging_solve_reports_divergence);
    RUN_TEST(test_divergence_after_last_scheduled_check_is_reported);
    RUN_TEST(test_non_finite_initial_residual_reports_divergence);

    /* NULL guard / edge case tests */
    RUN_TEST(test_poisson_create_invalid_method);
    RUN_TEST(test_poisson_init_null_solver);
    RUN_TEST(test_poisson_init_nx_too_small);
    RUN_TEST(test_poisson_init_ny_too_small);
    RUN_TEST(test_poisson_init_nz_degenerate);
    RUN_TEST(test_poisson_init_rejects_oversized_grid);
    RUN_TEST(test_multigrid_init_rejects_oversized_grid);
    RUN_TEST(test_poisson_compute_residual_null_solver);
    RUN_TEST(test_poisson_compute_residual_null_arrays);
    RUN_TEST(test_poisson_apply_bc_null);

    return UNITY_END();
}
