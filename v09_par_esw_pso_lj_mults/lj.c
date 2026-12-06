#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mkl.h>
#include "universal.h"
#include "lj.h"
#include "mkl-math.h"


void elem_param_match(char* elem, double* weight, double* sigma, double* epsilon) {
	if (strcmp(elem, "Ar") == 0) {
		*epsilon = 0.997;
		*sigma = 3.4;
		*weight = 39.95;
		// *epsilon = 1;
		// *sigma = 1;
		// *weight = 1;
	} else {
		fprintf(stderr, "%s is an unsupported element, exiting now\n", elem);
		exit(1);
	}
}

Constants* precalc_const(Atoms* atoms) {
	int atomn = atoms->atomn;
	double weight1, weight2;
	double epsilon, epsilon1, epsilon2; // kj/mol
	double sigma, sigma1, sigma2; // angstrom

	size_t const_block_size = sizeof(Constants) + (6 * atomn * atomn + 2 * atomn) * sizeof(double);
	Constants* const_block = calloc(1, const_block_size);

	double* mem = (double*) (const_block + 1);
	double* weights_vec = mem; mem += atomn;
	double* sqrt_weights_vec = mem; mem += atomn;
	double* weighted_m = mem; mem += atomn * atomn;
	double* e_m = mem; mem += atomn * atomn;
	double* s_m = mem; mem += atomn * atomn;
	double* s2_m = mem; mem += atomn * atomn;
	double* c6_m = mem; mem += atomn * atomn;
	double* c12_m = mem; mem += atomn * atomn;

	for (int i = 0; i < atomn; i++) {
		elem_param_match(atoms->types[i], &weight1, &sigma1, &epsilon1);
		weights_vec[i] = weight1;
		sqrt_weights_vec[i] = sqrt(weight1);

		for (int j = i; j < atomn; j++) {
			elem_param_match(atoms->types[j], &weight2, &sigma2, &epsilon2);
			sigma = (sigma1 + sigma2) / 2;
			epsilon = sqrt(epsilon1 * epsilon2);
			
			double sigma_sq = sigma * sigma;
			double sigma_6 = sigma_sq * sigma_sq * sigma_sq;
			double sigma_12 = sigma_6 * sigma_6;

			double c6 = 4 * epsilon * sigma_6;
			double c12 = 4 * epsilon * sigma_12;

			int ij = i * atomn + j;
			int ji = j * atomn + i;

			weighted_m[ij] = 1 / sqrt(weight1 * weight2);
			weighted_m[ji] = weighted_m[ij];
			e_m[ij] = epsilon;
			e_m[ji] = epsilon;
			s_m[ij] = sigma;
			s_m[ji] = sigma;
			s2_m[ij] = sigma_sq;
			s2_m[ji] = sigma_sq;
			c6_m[ij] = c6;
			c6_m[ji] = c6;
			c12_m[ij] = c12;
			c12_m[ji] = c12;

		}
	}
	const_block->weights_vec = weights_vec;
	const_block->sqrt_weights_vec = sqrt_weights_vec;
	const_block->weighted_m = weighted_m;
	const_block->e_m = e_m;
	const_block->s_m = s_m;
	const_block->s2_m = s2_m;
	const_block->c6_m = c6_m;
	const_block->c12_m = c12_m;

	return const_block;
}

static inline int lennard_jones_kernel(
	LJ_Mode mode,
	const double* restrict atom_arr,
	const int atomn,
	const Constants* restrict const_arr,
	double* restrict energy_out,
	double* restrict energy_gradient_arr_out,
	double* restrict grad_norm_sq_out,
	double* restrict hessian_out
) {

	if (mode >= CALC_GRAD)
		memset(energy_gradient_arr_out, 0, 3 * atomn * sizeof(double));
	if (mode == CALC_HESS)
		memset(hessian_out, 0, 9 * atomn * atomn * sizeof(double));

	double energy = 0;
	double grad_norm_sq = 0;

	for (int i = 0; i < atomn; i++) {
		for (int j = i + 1; j < atomn; j++) {
			double dx = (atom_arr[3 * i] - atom_arr[3 * j]);
			double dy = (atom_arr[3 * i + 1] - atom_arr[3 * j + 1]);
			double dz = (atom_arr[3 * i + 2] - atom_arr[3 * j + 2]);
			double r2 = dx * dx + dy * dy + dz * dz;
			if (r2 < 0.7 * const_arr->s2_m[atomn * i + j])
				goto invalid_step;
			double inv_r2 = 1.0 / r2;
			double inv_r6 = inv_r2 * inv_r2 * inv_r2;
			double inv_r12 = inv_r6 * inv_r6;

			double c6 = const_arr->c6_m[atomn * i + j];
			double c12 = const_arr->c12_m[atomn * i + j];
			
			double term12 = c12 * inv_r12;
			double term6 = c6 * inv_r6;

			energy += term12 - term6;

			// gradient calc
			double dV_ij_over_dx_i;
			if (mode >= CALC_GRAD) {

				dV_ij_over_dx_i = 6.0 * inv_r2 * ( - 2.0 * term12 + term6);

				double gx = dV_ij_over_dx_i * dx;
				double gy = dV_ij_over_dx_i * dy;
				double gz = dV_ij_over_dx_i * dz;

				energy_gradient_arr_out[3 * i] += gx;
				energy_gradient_arr_out[3 * i + 1] += gy;
				energy_gradient_arr_out[3 * i + 2] += gz;

				// ∂V/dxᵢ = - ∂V/dxⱼ
				energy_gradient_arr_out[3 * j] -= gx;
				energy_gradient_arr_out[3 * j + 1] -= gy;
				energy_gradient_arr_out[3 * j + 2] -= gz;
			}

			// hessian calc
			if (mode == CALC_HESS) {

				double d2V_ij_over_dr2 = 6 * inv_r2 * (26 * term12 - 7 * term6);

				double A_ij = dV_ij_over_dx_i;
				double B_ij = (d2V_ij_over_dr2 - A_ij) * inv_r2;
				double delta_x[3] = {dx, dy, dz};

				for (int a = 0; a < 3; a++) {
					for (int b = 0; b < 3; b++) {
						double H_iajb = - B_ij * delta_x[a] * delta_x[b] - (a == b ? A_ij : 0); 
						// off diagonal
						hessian_out[(3 * i + a) * 3 * atomn + (3 * j + b)] = H_iajb;
						hessian_out[(3 * j + a) * 3 * atomn + (3 * i + b)] = H_iajb;
						// diagonal
						hessian_out[(3 * i + a) * 3 * atomn + (3 * i + b)] -= H_iajb;
						hessian_out[(3 * j + a) * 3 * atomn + (3 * j + b)] -= H_iajb;
					}
				}
			}
		}
	}
	*energy_out = energy;

	if (mode >= CALC_GRAD) {
		// calculate the squared gradient norm: ||∇E||² = ∑g²
		for (int d = 0; d < 3 * atomn; d++) {
			double g = energy_gradient_arr_out[d];
			grad_norm_sq += g * g;
		}
		*grad_norm_sq_out = grad_norm_sq;
	}

	return 0;

	invalid_step:
	return 1;
}

int lennard_jones(
	LJ_Mode mode,
	const double* restrict atom_arr,
	const int atomn,
	const Constants* restrict const_arr,
	double* restrict energy_out,
	double* restrict energy_gradient_arr_out,
	double* restrict grad_norm_sq_out,
	double* restrict hessian_out
) {
	switch (mode) {
		case CALC_ENER:
			return lennard_jones_kernel(CALC_ENER, atom_arr, atomn, const_arr, energy_out, NULL,  NULL, NULL);
		case CALC_GRAD:
			return lennard_jones_kernel(CALC_GRAD, atom_arr, atomn, const_arr, energy_out, energy_gradient_arr_out, grad_norm_sq_out, NULL);
		case CALC_HESS:
			return lennard_jones_kernel(CALC_HESS, atom_arr, atomn, const_arr, energy_out, energy_gradient_arr_out, grad_norm_sq_out, hessian_out);
	}
	return 1;
}

double dot(const int n, const double* vec1, const int inc1, const double* vec2, const int inc2) {
	double scalar = 0;
	for (int i = 0; i < n; i++)
		scalar += vec1[inc1 * i] * vec2[inc2 * i];

	return scalar;
}

void calc_com(double* vector_arr, int atomn, double* weights_vec, double mol_weight, double* com_out) {
	double x = 0, y = 0, z = 0;
	for (int i = 0; i < atomn; i++) {
		x += vector_arr[3 * i] * weights_vec[i];
		y += vector_arr[3 * i + 1] * weights_vec[i];
		z += vector_arr[3 * i + 2] * weights_vec[i];
	}
	x /= mol_weight, y /= mol_weight, z /= mol_weight;

	for (int i = 0; i < atomn; i++) {
		com_out[3 * i] = x;
		com_out[3 * i + 1] = y;
		com_out[3 * i + 2] = z;
	}
}

void shift_to(double* vector_arr, double* dest, int dim) {
	for (int d = 0; d < dim; d++)
		vector_arr[d] -= dest[d];
}

void kabsch_optimal_rot(double* ref_arr, double* arr_to_align, int atomn, Kabsch_Arrays* kabsch_block) {

	double* q = ref_arr;
	double* p = arr_to_align;
	double* h = kabsch_block->h;
	double* s = kabsch_block->s;
	double* u = kabsch_block->u;
	double* vt = kabsch_block->vt;
	double* r = kabsch_block->r;
	double* id = kabsch_block->i;

	id[0] = 1.0; id[4] = 1.0; id[8] = 1.0;

	// 1) calc covariance matrix H = PᵀQ (3x3)
	// 2) perform SVD on H, H = USVᵀ
	// svd is in fortran & column major so U -> Vᵀ and Vᵀ -> U and i need to swap the pointers after svd
	// 3) calculate optimal rotation matrix R = VUᵀ
	// 4) calc det(R), if < 0 then its an improper rotation and V needs to be inverted (z = -z)
	// and then R recalculated

	cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 3, 3, atomn, 1.0, p, 3, q, 3, 0.0, h, 3);
	matrix_svd_flat(h, 3, 3, s, u, vt);
	double* dummy = u; u = vt; vt = dummy;
	cblas_dgemm(CblasRowMajor, CblasTrans, CblasTrans, 3, 3, 3, 1.0, vt, 3, u, 3, 0.0, r, 3);
	double det_r = 	  r[0] * (r[4] * r[8] - r[5] * r[7])
					- r[1] * (r[3] * r[8] - r[5] * r[6])
					+ r[2] * (r[3] * r[7] - r[4] * r[6]);
	if (det_r < 0) {
		vt[6] *= - 1; vt[7] *= - 1; vt[8] *= - 1;
		cblas_dgemm(CblasRowMajor, CblasTrans, CblasTrans, 3, 3, 3, 1.0, vt, 3, u, 3, 0.0, r, 3);
	}

	// check R for corruption
	// R needs to be orthogonal: RRᵀ - I = 0
	// cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 3, 3, 3, 1.0, r, 3, r, 3, -1.0, id, 3);
	// printf("\n");
	// for (int i = 0; i < 3; i++) {
	// 	for (int j = 0 ; j < 3; j++)
	// 		printf("%18.12f\t", id[3 * i + j]);
	// 	printf("\n");
	// }
	// printf("\n");
}

void kabsch_rotation(double* arr_to_rot, int atomn, Kabsch_Arrays* kabsch_block) {
	double* p = arr_to_rot;
	double* r = kabsch_block->r;
	double* rotated = kabsch_block->rotated;

	// 5) rotate P, P = PRᵀ
	// (to rotate a row vector its PRᵀ, PR is for column vectors)

	cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, atomn, 3, 3, 1.0, p, 3, r, 3, 0.0, rotated, 3);
	for (int i = 0; i < 3 * atomn; i++)
		arr_to_rot[i] = rotated[i];
}

void it_diag(const double* x_p, const int atomn, const double* weights_vec, double* eigval_out, double* eigenvec_out) {
	double Ixx = 0, Ixy = 0, Ixz = 0;
	double Iyx = 0, Iyy = 0, Iyz = 0;
	double Izx = 0, Izy = 0, Izz = 0;

	for (int i = 0; i < atomn; i++) {
		double x = x_p[3 * i];
		double y = x_p[3 * i + 1];
		double z = x_p[3 * i + 2];
		double m = weights_vec[i];

		Ixx += m * (y * y + z * z);
		Iyy += m * (x * x + z * z);
		Izz += m * (x * x + y * y);

		Ixy -= m * x * y;
		Ixz -= m * x * z;
		Iyz -= m * y * z;

	}
	Iyx = Ixy;
	Izx = Ixz;
	Izy = Iyz;
	
	eigenvec_out[0] = Ixx, eigenvec_out[1] = Ixy, eigenvec_out[2] = Ixz;
	eigenvec_out[3] = Iyx, eigenvec_out[4] = Iyy, eigenvec_out[5] = Iyz;
	eigenvec_out[6] = Izx, eigenvec_out[7] = Izy, eigenvec_out[8] = Izz;

	// calc the eigenvalues
	LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'V', 'U', 3, eigenvec_out, 3, eigval_out);
}

double it_eigv_similarity_check(double* coefs_p1, double* coefs_p2) {
	double rel_norm_sq = 0;
	for (int i = 0; i < 3; i++) {
		double rel_diff = (coefs_p1[i] - coefs_p2[i]) / (0.5 * (coefs_p1[i] + coefs_p2[i]) + 1E-8);
		rel_norm_sq += rel_diff * rel_diff;
	}
	rel_norm_sq /= 3;

	return rel_norm_sq;
}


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
) {

	// first convert the hessian into mass weighted cartesian coordinates
	for (int i = 0; i < dim; i++) {
		const int a1 = i / 3;
		for (int j = i; j < dim; j++) {
			const int a2 = j / 3;
			H_mwc_scr[dim * i + j] = H[dim * i + j] * const_arr->weighted_m[atomn * a1 + a2];
			H_mwc_scr[dim * j + i] = H_mwc_scr[dim * i + j];
		}
	}

	// generate the rotational vectors
	// double rot_vec[3][dim];
	const double* X = it_eigvec;
	// get the 3 eigenvectors of the X matrix since LAPACK_ROW_MAJOR returns column vectors
	// i.e. column k is the k-th principal axis eigenvector
	const double v0[3] = {X[0], X[3], X[6]};
	const double v1[3] = {X[1], X[4], X[7]};
	const double v2[3] = {X[2], X[5], X[8]};

	for (int i = 0; i < atomn; i++) {
		const double* r_i = &x[3 * i];
		const double w = const_arr->sqrt_weights_vec[i];

		const double P_ix = dot(3, r_i, 1, v0, 1);
		const double P_iy = dot(3, r_i, 1, v1, 1);
		const double P_iz = dot(3, r_i, 1, v2, 1);

		for (int j = 0; j < 3; j++) {
			rot_vec_scr[0 * dim + 3 * i + j] = (P_iy * v2[j] - P_iz * v1[j]) * w;
			rot_vec_scr[1 * dim + 3 * i + j] = (P_iz * v0[j] - P_ix * v2[j]) * w;
			rot_vec_scr[2 * dim + 3 * i + j] = (P_ix * v1[j] - P_iy * v0[j]) * w;
		}
	}

	// next step is to normalize them. the translational vectors dot with themselves can never be zero and are done outside of the hotloop.
	// for linear molecules, bc the eigensolver sorts the eigenvecs/eigenvals, the scalar product of the 1st rotational vector will be 0
	// (P_iy = P_iz = 0) so only rot_vec[0] gets dropped
	int extn = 6;
	int rotn = 0;
	for (int j = 0; j < 3; j++) {
		const double vj_dot_vj = dot(dim, &rot_vec_scr[dim * j], 1, &rot_vec_scr[dim * j], 1);
		if (fabs(vj_dot_vj) < 1E-10) {
			extn = 5;
			rotn = 1;
			continue;
		}
		const double scalar = 1 / sqrt(vj_dot_vj);
		for (int d = 0; d < dim; d++)
			rot_vec_scr[dim * j + d] *= scalar;
	}

	/* up next is MGS orthogonalization. starting from n given vectors v₁, ..., vₙ i need to find vectors n orthogonal u₁, ..., uₙ vectors
	   with a standard inner product. to do that, i remove components along the direction of vector uₖ for the rest of the vectors (> k)
	   while starting by removing the component along the direction of v₁ from all the other vectors

	   the vectors vₖ could be the external (translational and rotational) vectors + the remaining dim - extn but this risks a direction
	   not being accounted for, so i start with all the dim vectors + the external while cutting off the loop as soon as dim vectors are
	   generated
	*/

	// double v[(extn + dim) * dim];
	double* ptr = v_scr;
	memcpy(ptr, trans_vec, 3 * dim * sizeof(double)); 							ptr += 3 * dim;
	memcpy(ptr, &rot_vec_scr[dim * rotn], (extn - 3) * dim * sizeof(double)); 	ptr += (extn - 3) * dim;
	memset(ptr, 0, dim * dim * sizeof(double));
	for (int d = 0; d < dim; d++) {
		ptr[dim * d + d] = 1;
	}

	// D is u
	int vecn = 0;
	for (int i = 0; i < extn + dim && vecn < dim; i++) {
		const double norm_sq = dot(dim, &v_scr[dim * i], 1, &v_scr[dim * i], 1);
		if (norm_sq < 1E-10) continue;

		// D needs to be orthonormal so normalization goes here:
		const double inv_norm = 1 / sqrt(norm_sq);
		for (int d = 0; d < dim; d++) {
			v_scr[dim * i + d] *= inv_norm;
			D_out[dim * vecn + d] = v_scr[dim * i + d];
		}
		vecn++;

		// subtruct the components along the direction of uₖ from all the remaining uᵢ vectors
		for (int k = i + 1; k < extn + dim; k++) {
			const double proj = dot(dim, &v_scr[dim * k], 1, &v_scr[dim * i], 1);
			for (int d = 0; d < dim; d++)
				v_scr[dim * k + d] -= proj * v_scr[dim * i + d];
		}
	}
	const int intn = dim - extn;

	return intn;
}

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
) {
	// ---[ calculation of PRFO step ]------------------------------

	// first project the external vibrational modes out of the gradient vector.
	// to do that, the gradient will also need to be in mass weighted cartesians bc the transformation matrix also is.
	// btw force vector is f = - ∇E
	for (int d = 0; d < dim; d++) {
		g_mwc_scr[d] = g[d] / const_arr->sqrt_weights_vec[d / 3];
	}

	cblas_dgemv(CblasRowMajor, CblasNoTrans, intn, dim, -1, D_int, dim, g_mwc_scr, 1, 0, f_scr, 1);
	
	// then contruct the 2 partitioned matrices
	const int m_modesn = saddlen;
	const int n_modesn = intn - m_modesn;
	const int ldk = m_modesn + 1;
	const int ldi = n_modesn + 1;
	// double k_mode_m[ldk * ldk];
	// double i_mode_m[ldi * ldi];
	memset(k_mode_m_scr, 0, ldk * ldk * sizeof(double));
	memset(i_mode_m_scr, 0, ldi * ldi * sizeof(double));

	double k_uTf[m_modesn];
	for (int k = 0; k < m_modesn; k++) {
		const double uT_k_dot_f = dot(intn, &H_eigvec_int[k], intn, f_scr, 1);
		k_mode_m_scr[ldk * k + k] = H_eigval_int[k];
		k_mode_m_scr[ldk * k + ldk - 1] = - uT_k_dot_f;
		k_mode_m_scr[ldk * (ldk - 1) + k] = - uT_k_dot_f;
		k_uTf[k] = uT_k_dot_f;
	}

	double i_uTf[n_modesn];
	for (int i = 0; i < intn - m_modesn; i++) {
		const double uT_i_dot_f = dot(intn, &H_eigvec_int[i + m_modesn], intn, f_scr, 1);
		i_mode_m_scr[ldi * i + i] = H_eigval_int[i + m_modesn];
		i_mode_m_scr[ldi * i + ldi - 1] = - uT_i_dot_f;
		i_mode_m_scr[ldi * (ldi - 1) + i] = - uT_i_dot_f;
		i_uTf[i] = uT_i_dot_f;
	}

	// next those matrices are diagonalized and the eigenvalues are calculated
	double k_mode_lambda[ldk];
	double i_mode_lambda[ldi];

	LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'N', 'U', ldk, k_mode_m_scr, ldk, k_mode_lambda);
	LAPACKE_dsyev(LAPACK_ROW_MAJOR, 'N', 'U', ldi, i_mode_m_scr, ldi, i_mode_lambda);

	// γₚ is the largest eigenvalue of the k mode matrix
	// γₙ is the smallest eigenvalue of the i mode matrix
	const double gamma_p = k_mode_lambda[m_modesn];
	const double gamma_n = i_mode_lambda[0];

	// now calculate the step and its norm
	memset(prfo_step_out, 0, intn * sizeof(double));

	for (int k = 0; k < m_modesn; k++) {
		double num = k_uTf[k];
		double denom = H_eigval_int[k] - gamma_p;
		denom = (denom < 1E-12 && denom > -1E-12) ? 1E-12 : denom;
		double scalar = num / denom;
		// printf(">> mode-%-3d: num = %18.12f, λₖ = %18.12f, γₚ = %18.12f\n", k + 1, num, H_eigval_int[k], gamma_p);
		for (int d = 0; d < intn; d++) {
			double step = scalar * H_eigvec_int[d * intn + k];
			prfo_step_out[d] += step;
		}
	}
	for (int i = 0; i < intn - m_modesn; i++) {
		double num = i_uTf[i];
		double denom = H_eigval_int[i + m_modesn] - gamma_n;
		denom = (denom < 1E-12 && denom > -1E-12) ? 1E-12 : denom;
		double scalar = num / denom;
		// printf(">> mode-%-3d: num = %18.12f, λᵢ = %18.12f, γₙ = %18.12f\n", i + m_modesn + 1, num, H_eigval_int[i + m_modesn], gamma_n);
		for (int d = 0; d < intn; d++) {
			double step = scalar * H_eigvec_int[d * intn + i + m_modesn];
			prfo_step_out[d] += step;
		}
	}

	// matrix_print_flat(">> PRFO step:", prfo_step_out, intn, 1);
}

double calc_avg_sq_cluster_radius(int atomn, int dim, double* x) {
	double avg_sq_cluster_radius = 0;
	for (int d = 0; d < dim; d++)
		avg_sq_cluster_radius += x[d] * x[d];
	avg_sq_cluster_radius /= atomn;

	return avg_sq_cluster_radius;
}

void DFS(int atomn, int* adj_m, int* discovered, int vert, int* valid_walkn) {
	discovered[vert] = 1;
	(*valid_walkn)++;

	for (int i = 0; i < atomn; i++) {
		if (adj_m[atomn * vert + i] && discovered[i] == 0)
			DFS(atomn, adj_m, discovered, i, valid_walkn);
	}
}

int dissociation_check(int atomn, double* x, double* s2_m, int* adj_m_scr, int* discovered_scr) {

	// create adjacency matrix
	for (int i = 0; i < atomn; i++) {
		int zeroes_count = 0;
		for (int j = i + 1; j < atomn; j++) {
			adj_m_scr[atomn * i + j] = 1;
			adj_m_scr[atomn * j + i] = 1;

			double dx = x[3 * i] - x[3 * j];
			double dy = x[3 * i + 1] - x[3 * j + 1];
			double dz = x[3 * i + 2] - x[3 * j + 2];
			double d = dx * dx + dy * dy + dz * dz;

			if (d > 2.0 * s2_m[atomn * i + j]) {
				adj_m_scr[atomn * i + j] = 0;
				adj_m_scr[atomn * j + i] = 0;
				zeroes_count++;
			}
			// printf("[%d, %d] = %d, d² = %f, σ² = %f\n", i, j, adj_m[atomn * i + j], d, s2_m[atomn * i + j]);
		}
		// if a row is full of zeroes then that atom is dissociated
		if (zeroes_count >= atomn - 1)
			return 1;
	}

	// that doesnt account for the cluster splitting into multiple clusters tho.
	// a simple check is to make sure that starting from atom 0, i can hop onto all
	// the others while only hopping through adjacent atoms

	// ---[ Depth First Search ]------------------------------------
	memset(discovered_scr, 0, atomn * sizeof(int));
	int valid_walkn = 0;

	DFS(atomn, adj_m_scr, discovered_scr, 0, &valid_walkn);

	if (valid_walkn != atomn)
		return 1;
	// -------------------------------------------------------------
	return 0;
}
