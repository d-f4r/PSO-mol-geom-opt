#ifndef LJ_H
#define LJ_H

#include "main.h"
#include "pso_run.h"

typedef struct {
	double* weights_vec;
	double* sqrt_weights_vec;
	double* weighted_m;
	double* e_m;
	double* s_m;
	double* s2_m;
	double* c6_m;
	double* c12_m;
} Constants;

typedef struct {
	double* h; // 3x3
	double* s; // 3
	double* u; // 3x3
	double* vt; // 3x3
	double* r; // 3x3
	double* rotated; // atomn x 3
	double* i; // 3x3 id for check
} Kabsch_Arrays;

typedef enum {
	CALC_ENER = 0,
	CALC_GRAD = 1,
	CALC_HESS = 2
} LJ_Mode;

Constants* precalc_const(Atoms* atoms);

int lennard_jones(
	LJ_Mode mode,
	const double* restrict atom_arr,
	const int atomn,
	const Constants* restrict const_arr,
	double* restrict energy_out,
	double* restrict energy_gradient_arr_out,
	double* restrict grad_norm_sq_out,
	double* restrict hessian_out
);

double dot(const int n, const double* vec1, const int inc1, const double* vec2, const int inc2);
void calc_com(double* vector_arr, int atomn, double* weights_vec, double mol_weight, double* com_out);
void shift_to(double* vector_arr, double* dest, int dim);
void kabsch_optimal_rot(double* ref_arr, double* arr_to_align, int atomn, Kabsch_Arrays* kabsch_block);
void kabsch_rotation(double* arr_to_rot, int atomn, Kabsch_Arrays* kabsch_block);
void it_diag(const double* x_p, const int atomn, const double* weights_vec, double* eigval_out, double* eigenvec_out);
double it_eigv_similarity_check(double* coefs_p1, double* coefs_p2);

int int_transformation_gen(
	const int dim,
	const int atomn,
	const Constants* const_arr,
	const double* trans_vec,
	double* rot_vec_scr,
	const double* it_eigvec,
	const double* x,
	const double* H,
	double* H_mwc_scr,
	double* v_scr,
	double* D_out
);

void PRFO_step(
	const int dim,
	const int intn,
	const int saddlen,
	const Constants* const_arr,
	const double* g,
	const double* H_eigval_int,
	const double* H_eigvec_int,
	const double* D_int,
	double* g_mwc_scr,
	double* f_scr,
	double* k_mode_m_scr,
	double* i_mode_m_scr,
	double* prfo_step_out
);

double calc_avg_sq_cluster_radius(int atomn, int dim, double* x);
int dissociation_check(int atomn, double* x, double* s2_m, int* adj_m_scr, int* discovered_scr);

#endif
