/* A three-rank MPMD job with a deliberately fallible receiver. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    /* Bound a broken exchange even if the launcher loses contact with a rank. */
    alarm(45);
    MPI_Init(&argc, &argv);

    int rank, size, group_size, invalid, any_invalid;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int sender = argc == 5 && strcmp(argv[1], "sender") == 0;
    int receiver = argc == 5 && strcmp(argv[1], "receiver") == 0;
    MPI_Comm group;
    MPI_Comm_split(MPI_COMM_WORLD, sender, rank, &group);
    MPI_Comm_size(group, &group_size);
    MPI_Comm_free(&group);

    invalid = size != 3 || (!sender && !receiver)
        || (sender && (rank >= 2 || group_size != 2))
        || (receiver && (rank != 2 || group_size != 1));
    MPI_Allreduce(&invalid, &any_invalid, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any_invalid) {
        fprintf(stderr, "Unexpected MPI world or role layout on rank %d\n", rank);
        MPI_Finalize();
        return 2;
    }

    /* Leave time for a fresh Slurm observer to attach while the batch is active. */
    unsigned int hold = (unsigned int)atoi(argv[3]);
    if (hold)
        sleep(hold);

    if (sender) {
        int value = 17 + rank;
        MPI_Send(&value, 1, MPI_INT, 2, 0, MPI_COMM_WORLD);
    } else {
        int first, second;
        MPI_Recv(&first, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&second, 1, MPI_INT, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        invalid = first != 17 || second != 18;
        if (strcmp(argv[4], "-") != 0 && !freopen(argv[4], "w", stdout))
            invalid = 1;
        if (!invalid)
            invalid = printf("receiver ranks=%d payload=%d,%d\n", group_size, first, second) < 0
                || fflush(stdout) == EOF;
    }
    if (sender && rank == 0) {
        if (strcmp(argv[4], "-") != 0 && !freopen(argv[4], "w", stdout))
            invalid = 1;
        if (!invalid)
            invalid = printf("sender ranks=%d\n", group_size) < 0 || fflush(stdout) == EOF;
    }

    MPI_Allreduce(&invalid, &any_invalid, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    MPI_Finalize();
    if (any_invalid)
        return 2;
    return receiver && strcmp(argv[2], "fail") == 0 ? 7 : 0;
}
