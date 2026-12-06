// --[ swarm var init ]-----------------------------------------
double* x_p						= &swarm->x[dim * p];
double* v_p						= &swarm->v[dim * p];
double* g_p			 			= &swarm->g[dim * p];
double* pb_x_p					= &swarm->pb_x[dim * p];
double* pb_g_p					= &swarm->pb_g[dim * p];
double* pb_e_p					= &swarm->pb_e[p];
double* pb_f_p					= &swarm->pb_f[p];
double* pb_g_norm_sq_p 			= &swarm->pb_g_norm_sq[p];

double* tminus_x_p				= &swarm->tminus_x[dim * p];
double* tminus_v_p				= &swarm->tminus_v[dim * p];
double* tminus_g_p				= &swarm->tminus_g[dim * p];
double* tminus_pb_x_p			= &swarm->tminus_pb_x[dim * p];
double* tminus_pb_g_p			= &swarm->tminus_pb_g[dim * p];
double* tminus_pb_e_p			= &swarm->tminus_pb_e[p];
double* tminus_pb_f_p			= &swarm->tminus_pb_f[p];
double* tminus_pb_g_norm_sq_p 	= &swarm->tminus_pb_g_norm_sq[p];
// -------------------------------------------------------------


// --[ swarm props var init ]-----------------------------------
double* H_p 				 	= &swarm_props->H[dim * dim * p];
double* H_eigval_p 			 	= &swarm_props->H_eigval[dim * p];
double* H_eigvec_p 			 	= &swarm_props->H_eigvec[dim * dim * p];
double* IT_eigval_p 			= &swarm_props->IT_eigval[3 * p];
double* IT_eigvec_p 			= &swarm_props->IT_eigvec[9 * p];
double* pb_H_p 					= &swarm_props->pb_H[dim * dim * p];
double* pb_H_eigval_p           = &swarm_props->pb_H_eigval[dim * p];
double* pb_H_eigvec_p           = &swarm_props->pb_H_eigvec[dim * dim * p];
double* pb_IT_eigval_p 		 	= &swarm_props->pb_IT_eigval[3 * p];
double* tminus_pb_H_p 			= &swarm_props->tminus_pb_H[dim * dim * p];
double* tminus_pb_H_eigval_p	= &swarm_props->tminus_pb_H_eigval[dim * p];
double* tminus_pb_H_eigvec_p    = &swarm_props->tminus_pb_H_eigvec[dim * dim * p];
// -------------------------------------------------------------


// --[ scratch mem var init ]-----------------------------------
double* com_t 					= thread_scratch->particle_com;

double* H_mwc_t					= thread_scratch->H_mwc;
double* D_t						= thread_scratch->D;
double* H_DT_int_t				= thread_scratch->H_DT_int;
double* H_int_t					= thread_scratch->H_int;
double* rot_vec_t				= thread_scratch->rot_vec;
double* v_t						= thread_scratch->v;

double* g_mwc_t					= thread_scratch->g_mwc;
double* f_t						= thread_scratch->f;
double* k_mode_m_t				= thread_scratch->k_mode_m;
double* i_mode_m_t				= thread_scratch->i_mode_m;
// -------------------------------------------------------------

// --[ int scratch var init ]-----------------------------------
int* adj_m_t					= thread_iscratch->adj_m;
int* discovered_t				= thread_iscratch->discovered;
// -------------------------------------------------------------



