#include <stdio.h>
#include <stdlib.h>
#include <mkl.h>
#include <omp.h>
#include "main.h"
#include "read_write.h"
#include "pso_run.h"
#include "test.h"

void free_atoms(Atoms* atoms) {
	free(atoms->coords);
	for (int i = 0; i < atoms->atomn; i++)
		free(atoms->types[i]);
	free(atoms->types);
	free(atoms);
}

int main(void) {

	mkl_set_threading_layer(MKL_THREADING_SEQUENTIAL);
	omp_set_num_threads(16);

	char* filename = "./M1_LJ7.xyz";

	Atoms* atoms = malloc(sizeof(Atoms));
	read_in(filename, atoms);

	int investigate = 0;

	if (!investigate) {
		int swarm_size = 80;
		int eliten = 8;
		int max_iter = 4500;

		Swarm* swarm = pso_run(atoms, swarm_size, max_iter, eliten);

		free(swarm);
	} else {
		test_function(atoms);
	}


	free_atoms(atoms);

	return 0;
}
