#include <stdio.h>
#include <math.h>

#define MAX_T 10000
#define MAX_N 40
#define MAX_M 500

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s input_file solution_file\n", argv[0]);
        return 1;
    }

    FILE *fin = fopen(argv[1], "r");
    if (!fin) {
        fprintf(stderr, "Cannot open input file\n");
        return 1;
    }
    FILE *fsol = fopen(argv[2], "r");
    if (!fsol) {
        fprintf(stderr, "Cannot open solution file\n");
        fclose(fin);
        return 1;
    }

    int T, N, M, L, Type;
    if (fscanf(fin, "%d %d %d %d %d", &T, &N, &M, &L, &Type) != 5) {
        fprintf(stderr, "Bad header\n");
        fclose(fin);
        fclose(fsol);
        return 1;
    }

    static double base_reward[MAX_N];
    static double penalty_matrix[MAX_N][MAX_N];
    static double P[MAX_M][MAX_N][MAX_N];
    static int action_seq[MAX_T];

    for (int i = 0; i < N; ++i) {
        if (fscanf(fin, "%lf", &base_reward[i]) != 1) {
            fprintf(stderr, "Bad base_reward\n");
            fclose(fin);
            fclose(fsol);
            return 1;
        }
    }

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (fscanf(fin, "%lf", &penalty_matrix[i][j]) != 1) {
                fprintf(stderr, "Bad penalty_matrix\n");
                fclose(fin);
                fclose(fsol);
                return 1;
            }
        }
    }

    for (int a = 0; a < M; ++a) {
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (fscanf(fin, "%lf", &P[a][i][j]) != 1) {
                    fprintf(stderr, "Bad P\n");
                    fclose(fin);
                    fclose(fsol);
                    return 1;
                }
            }
        }
    }

    for (int t = 0; t < T; ++t) {
        int r = fscanf(fsol, "%d", &action_seq[t]);
        if (r != 1) {
            fprintf(stderr, "Bad solution sequence at t=%d (read=%d)\n", t + 1, r);
            fclose(fin);
            fclose(fsol);
            return 1;
        }
        if (action_seq[t] < 0 || action_seq[t] >= M) {
            fprintf(stderr, "Action out of range at t=%d: %d\n", t + 1, action_seq[t]);
            fclose(fin);
            fclose(fsol);
            return 1;
        }
    }

    fclose(fin);
    fclose(fsol);

    // compute mu
    double mu = 0.0;
    for (int i = 0; i < N; ++i) mu += base_reward[i];
    if (N > 0) mu /= (double)N;

    const double PI = 3.14159265358979323846;

    static double p_prev[MAX_N], p_new[MAX_N];

    for (int i = 0; i < N; ++i) p_prev[i] = 0.0;
    if (N > 0) p_prev[0] = 1.0;

    int prev_action = 0; // assume a_0 = 0
    double total_score = 0.0;

    for (int t = 1; t <= T; ++t) {
        int a = action_seq[t - 1];

        // compute reward for each state at time t
        double R_t[MAX_N];
        if (L == 0) {
            for (int s = 0; s < N; ++s) R_t[s] = base_reward[s];
        } else {
            double w = cos(2.0 * PI * (double)t / (double)L);
            for (int s = 0; s < N; ++s) {
                R_t[s] = mu + (base_reward[s] - mu) * w;
            }
        }

        // p_new = p_prev * P[a]
        for (int j = 0; j < N; ++j) p_new[j] = 0.0;
        for (int i = 0; i < N; ++i) {
            double pi = p_prev[i];
            if (pi == 0.0) continue;
            for (int j = 0; j < N; ++j) {
                p_new[j] += pi * P[a][i][j];
            }
        }

        // expected reward at time t
        double ER = 0.0;
        for (int j = 0; j < N; ++j) {
            ER += p_new[j] * R_t[j];
        }

        // penalty at time t (if switching and Type==1)
        double penalty = 0.0;
        if (Type == 1 && t > 1 && a != prev_action) {
            for (int i = 0; i < N; ++i) {
                double inner = 0.0;
                for (int j = 0; j < N; ++j) {
                    inner += P[a][i][j] * penalty_matrix[i][j];
                }
                penalty += p_prev[i] * inner;
            }
        }

        total_score += ER - penalty;

        for (int j = 0; j < N; ++j) p_prev[j] = p_new[j];
        prev_action = a;
    }

    printf("%.10f\n", total_score);
    return 0;
}
