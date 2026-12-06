#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mkl.h>
#include "main.h"
#include "lj.h"
#include "universal.h"

void test_function(Atoms* atoms) {

	const int atomn = atoms->atomn;
	const int dim = 3 * atomn;

	double it_eigval[3];
	double it_eigvec[9];

	Constants* const_arr = precalc_const(atoms);


	double mol_weight = 0;
	for (int i = 0; i < atomn; i++)
		mol_weight += const_arr->weights_vec[i];

	// initialize and normalize the translational vectors
	double trans_vec[3][dim];
	memset(trans_vec, 0, sizeof(trans_vec));
	double inv_sqrt_M = 1 / sqrt(mol_weight);
	for (int i = 0; i < atomn; i++) {
		double w = const_arr->sqrt_weights_vec[i] * inv_sqrt_M;
		trans_vec[0][3 * i] = w;
		trans_vec[1][3 * i + 1] = w;
		trans_vec[2][3 * i + 2] = w;
	}


	// center the guess geom
	double com[dim];
	calc_com(atoms->coords, atomn, const_arr->weights_vec, mol_weight, com);
	shift_to(atoms->coords, com, dim);

	double* x = atoms->coords;
	double g[dim];
	double H[dim * dim];


	double energy, g_norm_sq;
	lennard_jones(CALC_HESS, x, atomn, const_arr, &energy, g, &g_norm_sq, H);

	// the particle is already shifted to com so next calculate the inertia tensor eigenvals and eigenvecs
	it_diag(x, atomn, const_arr->weights_vec, it_eigval, it_eigvec);


	double H_mwc[dim * dim];
	double D[dim * dim];
	double rot_vec[3 * dim];
	double v[(6 + dim) * dim];
		const int intn = int_transformation_gen(
			dim, atomn, const_arr,
			*trans_vec, rot_vec,
			it_eigvec,
			x,
			H, H_mwc,
			v,
			D
		);
	double* D_int = &D[dim * (dim - intn)];

	// D is the tranformation matrix that projects out the translational and rotational modes
	// also D is a row matrix so to get the internal coordinates hessian i do H_int = D_int * H * D_intᵀ
	// where D_int is the later 3N - extn splice of D

	double H_DT_int[dim * intn];
	cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dim, intn, dim, 1, H_mwc, dim, D_int, dim, 0, H_DT_int, intn);
	double H_int[intn * intn];
	cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, intn, intn, dim, 1, D_int, dim, H_DT_int, intn, 0, H_int, intn);

	// calc hessian eigvals
	double H_eigvec[intn * intn];
	double H_eigval[intn];
	// memset(H_eigval_p, 0, intn * sizeof(double));
	memcpy(H_eigvec, H_int, intn * intn * sizeof(double));
	LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'V', 'U', intn, H_eigvec, intn, H_eigval);

	double prfo_step[intn];
	double g_mwc[dim], f[dim];
	double k_mode_m[9], i_mode_m[(dim - 5 - 2 + 1) * (dim - 5 - 2 + 1)];
	// PRFO_step(
	// 	dim, intn, 1, const_arr,
	// 	g, H_eigval, H_eigvec,
	// 	D_int,
	// 	g_mwc, f,
	// 	k_mode_m, i_mode_m,
	// 	prfo_step
	// );

	double step_norm_sq = 0;
	for (int d = 0; d < intn; d++)
		step_norm_sq += prfo_step[d] * prfo_step[d];

	double avg_sq_cluster_radius = 0;
	for (int d = 0; d < dim; d++)
		avg_sq_cluster_radius += x[d] * x[d];
	avg_sq_cluster_radius /= atomn;

	int adj_m[atomn * atomn], discovered[atomn];
	int is_dissociated = dissociation_check(atomn, x, const_arr->s2_m, adj_m, discovered);
	if (is_dissociated)
		printf("\n>> cluster dissociated\n");
	else
		printf("\n>> cluster is not dissociated\n");

	printf(">> average squared cluster radius = %12.8f\n", avg_sq_cluster_radius);

	printf(">> step norm sq = %f\n", step_norm_sq);

	printf(">> energy = %12.8f\n", energy);

	matrix_print_flat(">> Force vector:", f, intn, 1);

	matrix_print_flat("IC Hessian eigvecs:", H_eigvec, intn, intn);

	printf("\n>> IC Hessian eigvals:\n");
	for (int i = 0; i < intn; i++)
		printf("%3d\t%12.8f\n", i + 1, H_eigval[i]);

	free(const_arr);
}
