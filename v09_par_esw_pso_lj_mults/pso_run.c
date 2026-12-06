#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <string.h>
#include <omp.h>
#include <mkl.h>
#include "main.h"
#include "lj.h"
#include "pso_run.h"
#include "universal.h"

void swarm_alloc(int swarm_size, int dim, Swarm** swarm_out, SwarmProperties** swarm_props_out, Kabsch_Arrays** kabsch_block_out) {

	// alloc swarm
	size_t per_particle_mem = (10 * dim + 6) * sizeof(double);
	size_t block_size = sizeof(Swarm) + swarm_size * per_particle_mem;
	Swarm* swarm = calloc(1, block_size);
	if (!swarm) exit(1);

	double* mem = (double*) (swarm + 1);
	swarm->x						= mem; mem += swarm_size * dim;
	swarm->v						= mem; mem += swarm_size * dim;
	swarm->g						= mem; mem += swarm_size * dim;
	swarm->pb_x						= mem; mem += swarm_size * dim;
	swarm->pb_g						= mem; mem += swarm_size * dim;
	swarm->pb_e						= mem; mem += swarm_size;
	swarm->pb_f						= mem; mem += swarm_size;
	swarm->pb_g_norm_sq				= mem; mem += swarm_size;

	swarm->tminus_x					= mem; mem += swarm_size * dim;
	swarm->tminus_v					= mem; mem += swarm_size * dim;
	swarm->tminus_g					= mem; mem += swarm_size * dim;
	swarm->tminus_pb_x				= mem; mem += swarm_size * dim;
	swarm->tminus_pb_g				= mem; mem += swarm_size * dim;
	swarm->tminus_pb_e				= mem; mem += swarm_size;
	swarm->tminus_pb_f				= mem; mem += swarm_size;
	swarm->tminus_pb_g_norm_sq		= mem; mem += swarm_size;

	*swarm_out = swarm;

	// alloc swarm properties
	per_particle_mem = (6 * dim * dim + 3 * dim + 15) * sizeof(double);
	block_size = sizeof(SwarmProperties) + swarm_size * per_particle_mem;
	SwarmProperties* swarm_props = calloc(1, block_size);
	if (!swarm_props) exit(1);

	mem = (double*) (swarm_props + 1);
	swarm_props->H						= mem; mem += swarm_size * dim * dim;
	swarm_props->H_eigval				= mem; mem += swarm_size * dim;
	swarm_props->H_eigvec				= mem; mem += swarm_size * dim * dim;
	swarm_props->IT_eigval				= mem; mem += swarm_size * 3;
	swarm_props->IT_eigvec				= mem; mem += swarm_size * 9;
	swarm_props->pb_H					= mem; mem += swarm_size * dim * dim;
	swarm_props->pb_H_eigval			= mem; mem += swarm_size * dim;
	swarm_props->pb_H_eigvec			= mem; mem += swarm_size * dim * dim;
	swarm_props->pb_IT_eigval			= mem; mem += swarm_size * 3;
	swarm_props->tminus_pb_H			= mem; mem += swarm_size * dim * dim;
	swarm_props->tminus_pb_H_eigval		= mem; mem += swarm_size * dim;
	swarm_props->tminus_pb_H_eigvec		= mem; mem += swarm_size * dim * dim;

	*swarm_props_out = swarm_props;

	// alloc the mem kabsch needs for each particle
	per_particle_mem = (48 + dim) * sizeof(double);
	block_size = swarm_size * (sizeof(Kabsch_Arrays) + per_particle_mem);
	Kabsch_Arrays* kabsch_block = calloc(1, block_size);
	if (!kabsch_block) exit(1);

	mem = (double*)(kabsch_block + swarm_size);
	for (int p = 0; p < swarm_size; p++) {
		Kabsch_Arrays* kabsch_arr = &kabsch_block[p];
		kabsch_arr->h		= mem; mem += 9;
		kabsch_arr->s		= mem; mem += 3;
		kabsch_arr->u		= mem; mem += 9;
		kabsch_arr->vt		= mem; mem += 9;
		kabsch_arr->r		= mem; mem += 9;
		kabsch_arr->rotated	= mem; mem += dim;
		kabsch_arr->i		= mem; mem += 9;
	}

	*kabsch_block_out = kabsch_block;
}

void scratch_alloc(int swarm_size, int dim, int atomn, Scratch** scratch_out, IntScratch** int_scratch_out) {
	int max_threads = omp_get_max_threads();

	size_t general_mem = dim * sizeof(double);
	size_t vibana_mem = (3 * dim * dim + (dim - 5) * (dim - 5) + 3 * dim + (6 + dim) * dim) * sizeof(double);
	size_t prfo_mem = (2 * dim + 9 + (dim - 5 - 2 + 1) * (dim - 5 - 2 + 1)) * sizeof(double);
	size_t block_size = max_threads * (sizeof(Scratch) + general_mem + vibana_mem + prfo_mem);
	Scratch* scratch = malloc(block_size);
	if (!scratch) exit(1);

	double* mem = (double*) (scratch + max_threads);
	for (int t = 0; t < max_threads; t++) {
		Scratch* thread_scratch = &scratch[t];
		thread_scratch->particle_com = mem; 	mem += dim;

		thread_scratch->H_mwc = mem; 			mem += dim * dim;
		thread_scratch->D = mem; 				mem += dim * dim;
		thread_scratch->H_DT_int = mem; 		mem += dim * dim;
		thread_scratch->H_int = mem; 			mem += (dim - 5) * (dim - 5);
		thread_scratch->rot_vec = mem; 			mem += 3 * dim;
		thread_scratch->v = mem; 				mem += (6 + dim) * dim;

		thread_scratch->g_mwc = mem; 			mem += dim;
		thread_scratch->f = mem;	 			mem += dim;
		thread_scratch->k_mode_m = mem;			mem += 3 * 3;
		thread_scratch->i_mode_m = mem;			mem += (dim - 5 - 2 + 1) * (dim - 5 - 2 + 1);
	}

	*scratch_out = scratch;



	size_t diss_mem = (atomn * atomn + atomn) * sizeof(int);
	block_size = max_threads * (sizeof(IntScratch) + diss_mem);
	IntScratch* iscratch = malloc(block_size);
	if (!iscratch) exit(1);

	int* imem = (int*) (iscratch + max_threads);
	for (int t = 0; t < max_threads; t++) {
		IntScratch* thread_iscratch = &iscratch[t];
		thread_iscratch->adj_m = imem; 			imem += atomn * atomn;
		thread_iscratch->discovered = imem; 	imem += atomn;
	}

	*int_scratch_out = iscratch;
}

static double* ref_score = NULL;

int sort_elites(const void* a, const void* b) {
	const int idx_a = *(const int*) a;
	const int idx_b = *(const int*) b;

	if (ref_score[idx_a] < ref_score[idx_b]) return -1;
	if (ref_score[idx_a] > ref_score[idx_b]) return 1;
	return 0;
}

double score_f(int dim, int intn, double e, double g, double prfo_step_norm, double R, double* H_eigval) {

	double score = prfo_step_norm * exp(e);

	return score;
}

Swarm* pso_run(Atoms* atoms, int swarm_size, int max_iter, int eliten) {

	// ---[ PREREQS ]-----------------------------------------------
	const int atomn = atoms->atomn;
	const int dim = 3 * atomn;
	const size_t particle_size = dim * sizeof(double);
	const int uniq_comb = (atomn * atomn - atomn) / 2;

	// pre calc constants
	Constants* const_arr = precalc_const(atoms);
	double mean_sigma = 0, mean_epsilon = 0;
	for (int i = 0; i < atomn; i++)
		for (int j = i + 1; j < atomn; j++) {
			mean_sigma += const_arr->s_m[atomn * i + j];
			mean_epsilon += const_arr->e_m[atomn * i + j];
		}
	mean_sigma /= uniq_comb;
	mean_epsilon /= uniq_comb;
	// -------------------------------------------------------------

	// ---[ PSO PARAMS ]--------------------------------------------
	// const double max_x_perturbation = 0.75 *  mean_sigma;
	// const double max_v_perturbation = 0.03 * mean_sigma;
	const double max_x_perturbation = 1.00 *  mean_sigma;
	const double max_v_perturbation = 0.10 * mean_sigma;

	// const double w_start = 0.9, w_end = 0.4;
	const double w_start = 0.749, w_end = 0.749;
	// const double v_max_start = 0.6 * mean_sigma, v_max_end = 0.05 * mean_sigma;
	const double v_max_start = 0.6 * mean_sigma, v_max_end = 0.005 * mean_sigma;
	const int explor_iter_max = 1000;
	const int explor_iter = (max_iter < explor_iter_max) ? max_iter : explor_iter_max;

	const double similarity_thresh_start = 0.04;
	const double similarity_thresh_end = 0.0001;
	// -------------------------------------------------------------

	// ---[ one off stuff ]-----------------------------------------
	// init elites arrs
	int elites[eliten];
	int is_elite[swarm_size], scoreboard[swarm_size];
	for (int p = 0; p < swarm_size; p++) {
		is_elite[p] = 0;
		scoreboard[p] = p;
	}

	// calc mol mass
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

	// init internal dimension arrs
	int dim_int[swarm_size];
	int pb_dim_int[swarm_size];
	// -------------------------------------------------------------


	// ===[ INIT SWARM ]============================================

	Swarm* swarm = NULL;
	SwarmProperties* swarm_props = NULL;
	Kabsch_Arrays* kabsch_block = NULL;
	Scratch* scratch = NULL;
	IntScratch* iscratch = NULL;

	swarm_alloc(swarm_size, dim, &swarm, &swarm_props, &kabsch_block);
	scratch_alloc(swarm_size, dim, atomn, &scratch, &iscratch);

	// create a seed for each particle bc rand is not thread safe
	unsigned int swarm_seeds[swarm_size];
	for (int p = 0; p < swarm_size; p++)
		swarm_seeds[p] = (unsigned int) rand();

	// center the guess geom
	double* com = scratch->particle_com;
	calc_com(atoms->coords, atomn, const_arr->weights_vec, mol_weight, com);
	shift_to(atoms->coords, com, dim);

	// ---[ parallel init ]-----------------------------------------
	#pragma omp parallel for schedule(guided, 2)
	for (int p = 0; p < swarm_size; p++) {

		int thread_number = omp_get_thread_num();
		Scratch* thread_scratch = &scratch[thread_number];
		IntScratch* thread_iscratch = &iscratch[thread_number];

		// init all swarm variables
		#include "./var_init.inc"

		re_init:
		for (int d = 0; d < dim; d++) {
			x_p[d] = atoms->coords[d] + ((double) rand_r(&swarm_seeds[p]) / RAND_MAX) * 2 * max_x_perturbation - max_x_perturbation;
			v_p[d] = ((double) rand_r(&swarm_seeds[p]) / RAND_MAX) * 2 * max_v_perturbation - max_v_perturbation;
		}

		// center to com
		calc_com(x_p, atomn, const_arr->weights_vec, mol_weight, com_t);
		shift_to(x_p, com_t, dim);
		shift_to(v_p, com_t, dim);

		double energy, g_norm_sq_p;
		int invalid_step = lennard_jones(CALC_HESS, x_p, atomn, const_arr, &energy, g_p, &g_norm_sq_p, H_p);
		int is_dissociated = dissociation_check(atomn, x_p, const_arr->s2_m, adj_m_t, discovered_t);
		if (invalid_step)
			goto re_init;

		double avg_sq_cluster_radius = calc_avg_sq_cluster_radius(atomn, dim, x_p);

		// ---[ project external modes out ]----------------------------
		//
		it_diag(x_p, atomn, const_arr->weights_vec, IT_eigval_p, IT_eigvec_p);
		for (int i = 0; i < 3; i++)
			swarm_props->pb_IT_eigval[3 * p + i] = swarm_props->IT_eigval[3 * p + i];

		const int intn = int_transformation_gen(
			dim, atomn, const_arr,
			*trans_vec, rot_vec_t,
			IT_eigvec_p,
			x_p,
			H_p, H_mwc_t,
			v_t,
			D_t
		);
		dim_int[p] = intn;
		double* D_int_t = &D_t[dim * (dim - intn)];

		cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dim, intn, dim, 1, H_mwc_t, dim, D_int_t, dim, 0, H_DT_int_t, intn);
		cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, intn, intn, dim, 1, D_int_t, dim, H_DT_int_t, intn, 0, H_int_t, intn);
		//
		// -------------------------------------------------------------

		// calc hessian eigvals & eigvecs
		memcpy(H_eigvec_p, H_int_t, intn * intn * sizeof(double));
		LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'V', 'U', intn, H_eigvec_p, intn, H_eigval_p);

		// ---[ PRFO step ]---------------------------------------------
		//
		double prfo_step[intn];
		PRFO_step(
			dim, intn, 1, const_arr,
			g_p, H_eigval_p, H_eigvec_p,
			D_int_t,
			g_mwc_t, f_t,
			k_mode_m_t, i_mode_m_t,
			prfo_step
		);

		double step_norm_sq = 0;
		for (int d = 0; d < intn; d++)
			step_norm_sq += prfo_step[d] * prfo_step[d];
		//
		// -------------------------------------------------------------

		// score particle
		double score = score_f(dim, intn, energy, g_norm_sq_p, step_norm_sq, avg_sq_cluster_radius, H_eigval_p);

		// update bests
		*pb_e_p = energy;
		*tminus_pb_e_p = energy;
		*pb_g_norm_sq_p = g_norm_sq_p;
		*tminus_pb_g_norm_sq_p = g_norm_sq_p;
		*pb_f_p = score;
		*tminus_pb_f_p = score;
	}
	memcpy(swarm->pb_x, swarm->x, swarm_size * particle_size);
	memcpy(swarm->tminus_pb_x, swarm->pb_x, swarm_size * particle_size);
	memcpy(swarm->pb_g, swarm->g, swarm_size * particle_size);
	memcpy(swarm->tminus_pb_g, swarm->pb_g, swarm_size * particle_size);
	memcpy(swarm_props->pb_H, swarm_props->H, swarm_size * dim * particle_size);
	memcpy(swarm_props->tminus_pb_H, swarm_props->H, swarm_size * dim * particle_size);
	memcpy(swarm_props->pb_H_eigval, swarm_props->H_eigval, swarm_size * particle_size);
	memcpy(swarm_props->tminus_pb_H_eigval, swarm_props->H_eigval, swarm_size * particle_size);
	memcpy(swarm_props->pb_H_eigvec, swarm_props->H_eigvec, swarm_size * dim * particle_size);
	memcpy(swarm_props->tminus_pb_H_eigvec, swarm_props->H_eigvec, swarm_size * dim * particle_size);
	memcpy(swarm_props->pb_IT_eigval, swarm_props->IT_eigval, swarm_size * 3 * sizeof(double));

	// ---[ serial elites init ]------------------------------------
	ref_score = swarm->pb_f;
	qsort(scoreboard, swarm_size, sizeof(int), sort_elites);

	for (int k = 0; k < eliten; k++) {
		is_elite[scoreboard[k]] = 1;
		elites[k] = scoreboard[k];
	}
	// =============================================================


	// =============================================================
	// ===[ PSO OPT RUN ]===========================================
	// =============================================================

	for (int iter = 0; iter < max_iter; iter++) {

		double pso_progress = (iter < explor_iter) ? (double) iter / explor_iter : 1;
		double end_of_run_factor = pso_progress;

		double w = w_start - (w_start - w_end) * end_of_run_factor;
		double v_max = v_max_start - (v_max_start - v_max_end) * end_of_run_factor;

		double phi_max = 24 * (1 - w * w) / (7 - 5 * w);
		double phi = 0.8 * phi_max;

		double a1_start = 0.5, a1_end = 1 - a1_start;
		double a2_start = 0.5, a2_end = 1 - a2_start;
		double a1 = a1_start - (a1_start - a1_end) * end_of_run_factor;
		double a2 = a2_start - (a2_start - a2_end) * end_of_run_factor;

		double c1 = a1 * phi;
		double c2 = a2 * phi;

		double similarity_thresh = similarity_thresh_start - (similarity_thresh_start - similarity_thresh_end) * end_of_run_factor;

		memcpy(swarm->tminus_x, swarm->x, swarm_size * particle_size);
		memcpy(swarm->tminus_v, swarm->v, swarm_size * particle_size);
		memcpy(swarm->tminus_g, swarm->g, swarm_size * particle_size);

		// ---[ parallel run ]------------------------------------------
		#pragma omp parallel for schedule(guided, 2)
		for (int p = 0; p < swarm_size; p++) {

			int thread_number = omp_get_thread_num();
			Scratch* thread_scratch = &scratch[thread_number];
			IntScratch* thread_iscratch = &iscratch[thread_number];

			#include "./var_init.inc"

			// ---[ ring-n topology ]-------------------------------------------
			int ringn = 1;
			int lb_idx = p;
			double lb_f_p = swarm->tminus_pb_f[p];
			for (int n = - ringn; n < ringn + 1; n++) {
				int idx = (n < 0) ? (p + n + swarm_size) % swarm_size : (p + n) % swarm_size;
				if (idx == p) continue;

				if (!is_elite[idx] && swarm->tminus_pb_f[idx] < lb_f_p) {
					lb_f_p = swarm->tminus_pb_f[idx];
					lb_idx = idx;
				}
			}
			double* lb_x_p = &swarm->tminus_pb_x[lb_idx * dim];
			double c2_p = (is_elite[p]) ? 0 : c2;
			// -------------------------------------------------------------

			// store prev iter to revert in case the step results in a collision
			// memcpy(tminus_x_p, x_p, particle_size);
			// memcpy(tminus_v_p, v_p, particle_size);
			// memcpy(tminus_g_p, g_p, particle_size);

			// calc velocity update
			unsigned int* seed = &swarm_seeds[p];
			for (int d = 0; d < dim; d++) {
				double r1 = (double) rand_r(seed) / RAND_MAX;
				double r2 = (double) rand_r(seed) / RAND_MAX;

				v_p[d] *= w;
				v_p[d] += c1 * r1 * (tminus_pb_x_p[d] - x_p[d]);
				v_p[d] += c2_p * r2 * (lb_x_p[d] - x_p[d]);

				v_p[d] = (v_p[d] > v_max) ? v_max : v_p[d];
				v_p[d] = (v_p[d] < - v_max) ? - v_max : v_p[d];

				// update positions
				x_p[d] += v_p[d];
			}

			// center to com
			calc_com(x_p, atomn, const_arr->weights_vec, mol_weight, com_t);
			shift_to(x_p, com_t, dim);
			shift_to(v_p, com_t, dim);

			double avg_sq_cluster_radius = calc_avg_sq_cluster_radius(atomn, dim, x_p);

			// calc lj energy for particle p and check for step validity
			// if the step is invalid send the velocity to the oposite direction and half it
			// while keeping previous pos and energy
			double energy, g_norm_sq_p;
			int invalid_step = lennard_jones(CALC_HESS, x_p, atomn, const_arr, &energy, g_p, &g_norm_sq_p, H_p);
			int is_dissociated = dissociation_check(atomn, x_p, const_arr->s2_m, adj_m_t, discovered_t);
			if (invalid_step) {
				for (int d = 0; d < dim; d++) {
					v_p[d] =  - 0.5 * tminus_v_p[d];
					x_p[d] = tminus_x_p[d];
					g_p[d] = tminus_g_p[d];
				}
				continue;
			}


			// ---[ project external modes out ]----------------------------
			//
			// the particle is already shifted to com so next calculate the inertia tensor eigenvals and eigenvecs
			it_diag(x_p, atomn, const_arr->weights_vec, IT_eigval_p, IT_eigvec_p);

			// the translational and rotational modes of the hessian have zero eigenvalues only on stationary points.
			// so i need to separate translation and rotation out (source Gaussian docs)

			const int intn = int_transformation_gen(
				dim, atomn, const_arr,
				*trans_vec, rot_vec_t,
				IT_eigvec_p,
				x_p,
				H_p, H_mwc_t,
				v_t,
				D_t
			);
			dim_int[p] = intn;
			double* D_int_t = &D_t[dim * (dim - intn)];

			// D is the tranformation matrix that projects out the translational and rotational modes
			// also D is a row matrix so to get the internal coordinates hessian i do Hᵢₙₜ = Dᵢₙₜ * H * Dᵢₙₜᵀ
			// where D_int is the later 3N - extn splice of D

			cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, dim, intn, dim, 1, H_mwc_t, dim, D_int_t, dim, 0, H_DT_int_t, intn);
			cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, intn, intn, dim, 1, D_int_t, dim, H_DT_int_t, intn, 0, H_int_t, intn);
			//
			// -------------------------------------------------------------

			// calc hessian eigvals
			memcpy(H_eigvec_p, H_int_t, intn * intn * sizeof(double));
			LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'V', 'U', intn, H_eigvec_p, intn, H_eigval_p);

			// ---[ PRFO step ]---------------------------------------------
			//
			double prfo_step[intn];
			double prfo_k_mode[intn];
			double prfo_i_mode[intn];
			PRFO_step(
				dim, intn, 1, const_arr,
				g_p, H_eigval_p, H_eigvec_p,
				D_int_t,
				g_mwc_t, f_t,
				k_mode_m_t, i_mode_m_t,
				prfo_step
			);

			double step_norm_sq = 0;
			for (int d = 0; d < intn; d++)
				step_norm_sq += prfo_step[d] * prfo_step[d];
			//
			// -------------------------------------------------------------

			double score = score_f(dim, intn, energy, g_norm_sq_p, step_norm_sq, avg_sq_cluster_radius, H_eigval_p);
			double prev_score = *tminus_pb_f_p;

			if (score < prev_score) {
				*pb_e_p = energy;
				*pb_g_norm_sq_p = g_norm_sq_p;
				*pb_f_p = score;
				memcpy(pb_x_p, x_p, particle_size);
				memcpy(pb_g_p, g_p, particle_size);
				memcpy(pb_H_p, H_p, dim * particle_size);
				memcpy(pb_H_eigval_p, H_eigval_p, particle_size);
				memcpy(pb_H_eigvec_p, H_eigvec_p, dim * particle_size);
				for (int i = 0; i < 3; i++)
					swarm_props->pb_IT_eigval[3 * p + i] = swarm_props->IT_eigval[3 * p + i];

				// store the internal mode dimensions for p
				pb_dim_int[p] = dim_int[p];
			}
		}
		// ---[ any serial job that needs to be done ]------------------

		// update pb of prev iter
		memcpy(swarm->tminus_pb_x, swarm->pb_x, swarm_size * particle_size);
		memcpy(swarm->tminus_pb_g, swarm->pb_g, swarm_size * particle_size);
		memcpy(swarm->tminus_pb_e, swarm->pb_e, swarm_size * sizeof(double));
		memcpy(swarm->tminus_pb_g_norm_sq, swarm->pb_g_norm_sq, swarm_size * sizeof(double));
		memcpy(swarm->tminus_pb_f, swarm->pb_f, swarm_size * sizeof(double));
		memcpy(swarm_props->tminus_pb_H, swarm_props->pb_H, swarm_size * dim * particle_size);
		memcpy(swarm_props->tminus_pb_H_eigval, swarm_props->pb_H_eigval, swarm_size * particle_size);
		memcpy(swarm_props->tminus_pb_H_eigvec, swarm_props->pb_H_eigvec, swarm_size * dim * particle_size);

		// update elites arr
		for (int p = 0; p < swarm_size; p++)
			is_elite[p] = 0;

		ref_score = swarm->pb_f;
		qsort(scoreboard, swarm_size, sizeof(int), sort_elites);

		// set the condition for the elites to be a different structure than the already existing ones
		elites[0] = scoreboard[0];
		is_elite[scoreboard[0]] = 1;
		int elite_count = 1, p = 1;
		while (elite_count < eliten && p < swarm_size) {
			int unique_elite = 1;
			for (int k = 0; k < elite_count; k++)
				if (it_eigv_similarity_check(&swarm_props->pb_IT_eigval[3 * scoreboard[p]], &swarm_props->pb_IT_eigval[3 * elites[k]]) < similarity_thresh) {
					unique_elite = 0;
					break;
				}
			if (unique_elite) {
				elites[elite_count] = scoreboard[p]; 
				is_elite[scoreboard[p]] = 1;
				elite_count++;
			}
			p++;
		}
	}

	// =============================================================
	// ===[ PSO OPT RUN END ]=======================================
	// =============================================================

	double uniqueness_m[swarm_size * swarm_size];
	for (int i = 0; i < swarm_size; i++) {
		double* coefs_p1 = &swarm_props->pb_IT_eigval[3 * i];
		for (int j = 0; j < swarm_size; j++) {
			double* coefs_p2 = &swarm_props->pb_IT_eigval[3 * j];
			double eigv_norm_sq = it_eigv_similarity_check(coefs_p1, coefs_p2);
			uniqueness_m[swarm_size * i + j] = eigv_norm_sq;
		}
	}
	// matrix_print_flat("uniqueness matrix:\n", uniqueness_m, swarm_size, swarm_size);

	printf("\nswarm converged to:\n");
	for (int k = 0; k < swarm_size; k++) {
		int idx_p = scoreboard[k];
		int im_freqn = 0;
		int intn = pb_dim_int[idx_p];
		for (int i = 0; i < intn; i++)
			if (swarm_props->pb_H_eigval[dim * idx_p + i] < 0)
				im_freqn++;
		double avg_sq_cluster_radius = calc_avg_sq_cluster_radius(atomn, dim, &swarm->pb_x[idx_p * dim]);
		printf("rank %3d (p = %3d): E = %12.8f kj/mol, ||∇E||² = %.4E, # of ifreq = %3d, λ₁ = %8.4f, score = %.4E, R = %6.4f",
			k + 1,
			idx_p + 1,
			swarm->pb_e[idx_p],
			swarm->pb_g_norm_sq[idx_p],
			im_freqn,
			swarm_props->pb_H_eigval[dim * idx_p + 0],
			swarm->pb_f[idx_p],
			avg_sq_cluster_radius
		);

		if (is_elite[idx_p])
			printf("\t <--- is elite");
		printf("\n");
	}

	// printf("\nbest geom:\n");
	// for (int i = 0; i < atomn; i++) {
	// 	printf("%s\t%12.8f\t%12.8f\t%12.8f\n", atoms->types[i], swarm->pb_x[indices[0] * i], swarm->pb_x[indices[0] * i + 1], swarm->pb_x[indices[0] * i + 2]);
	// }
	// printf("\n");

	// FILE* wfinal = fopen("final_geoms.xyz", "w");
	// fprintf(wfinal, "%d\n\n", atomn * swarm_size);
	// for (int p = 0; p < swarm_size; p++) {
	// 	double* pb_x_p = &swarm->pb_x[p * dim];
	// 	for (int a = 0; a < atomn; a++) {
	// 		fprintf(wfinal, "P%d\t%18.12f\t%18.12f\t%18.12f\n", p + 1, pb_x_p[3 * a], pb_x_p[3 * a + 1], pb_x_p[3 * a + 2]);
	// 	}
	// }
	// fclose(wfinal);

	free(swarm_props);
	free(kabsch_block);
	free(const_arr);
	free(scratch);
	free(iscratch);

	return swarm;
}
