#include <stdio.h>
#include <math.h>

#define MAX_T 10005
#define MAX_N 40
#define MAX_M 500
#define K_MAX 6
#define CAND_MAX (K_MAX + 2)
#define NEG_INF (-1e100)
#define PI 3.14159265358979323846

// Evaluate the expected total score of a given action sequence
static double eval_sequence(
    int T, int N, int M, int L, int Type,
    const double P[MAX_M][MAX_N][MAX_N],
    const double base_reward[MAX_N],
    const double penalty_matrix[MAX_N][MAX_N],
    const int actions[MAX_T]
) {
    static double p_prev[MAX_N], p_cur[MAX_N];
    int i, j, t;

    // Initial distribution: all probability mass on state 0
    for (i = 0; i < N; ++i) {
        p_prev[i] = 0.0;
    }
    if (N > 0) {
        p_prev[0] = 1.0;
    }

    double mu = 0.0;
    for (i = 0; i < N; ++i) mu += base_reward[i];
    if (N > 0) mu /= (double)N;

    double two_pi_over_L = 0.0;
    if (L > 0) {
        two_pi_over_L = 2.0 * PI / (double)L;
    }

    int prev_a = 0;
    double total = 0.0;

    for (t = 1; t <= T; ++t) {
        int a = actions[t - 1];

        // p_cur = p_prev * P[a]
        for (j = 0; j < N; ++j) p_cur[j] = 0.0;
        for (i = 0; i < N; ++i) {
            double pi = p_prev[i];
            if (pi == 0.0) continue;
            const double *rowP = P[a][i];
            for (j = 0; j < N; ++j) {
                p_cur[j] += pi * rowP[j];
            }
        }

        // Reward
        double reward = 0.0;
        if (L == 0) {
            for (j = 0; j < N; ++j) {
                reward += p_cur[j] * base_reward[j];
            }
        } else {
            double w = cos(two_pi_over_L * (double)t);
            for (j = 0; j < N; ++j) {
                double bj = base_reward[j];
                double rj = mu + w * (bj - mu);
                reward += p_cur[j] * rj;
            }
        }

        // Switching penalty
        double pen = 0.0;
        if (Type == 1 && a != prev_a) {
            for (i = 0; i < N; ++i) {
                double pi = p_prev[i];
                if (pi == 0.0) continue;
                const double *rowP = P[a][i];
                const double *rowC = penalty_matrix[i];
                for (j = 0; j < N; ++j) {
                    pen += pi * rowP[j] * rowC[j];
                }
            }
        }

        total += reward - pen;

        for (j = 0; j < N; ++j) {
            p_prev[j] = p_cur[j];
        }
        prev_a = a;
    }

    return total;
}

int main(void) {
    int T, N, M, L, Type;
    if (scanf("%d %d %d %d %d", &T, &N, &M, &L, &Type) != 5) {
        return 0;
    }

    static double base_reward[MAX_N];
    static double penalty_matrix[MAX_N][MAX_N];
    static double P[MAX_M][MAX_N][MAX_N];

    // Base rewards
    for (int i = 0; i < N; ++i) {
        if (scanf("%lf", &base_reward[i]) != 1) return 0;
    }

    // N×N switching penalty matrix
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (scanf("%lf", &penalty_matrix[i][j]) != 1) return 0;
        }
    }

    // M transition matrices of size N×N
    for (int a = 0; a < M; ++a) {
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (scanf("%lf", &P[a][i][j]) != 1) return 0;
            }
        }
    }

    // Precompute mu, penalty_weight, reward_weight and drift_weight
    double mu = 0.0;
    for (int i = 0; i < N; ++i) mu += base_reward[i];
    if (N > 0) mu /= (double)N;

    static double penalty_weight[MAX_M][MAX_N];
    static double reward_weight[MAX_M][MAX_N];
    static double drift_weight[MAX_M][MAX_N];
    static double delta_reward[MAX_N];

    for (int j = 0; j < N; ++j) {
        delta_reward[j] = base_reward[j] - mu;
    }

    for (int a = 0; a < M; ++a) {
        for (int i = 0; i < N; ++i) {
            double sumC = 0.0, sumR = 0.0, sumD = 0.0;
            for (int j = 0; j < N; ++j) {
                double pij = P[a][i][j];
                sumC += pij * penalty_matrix[i][j];
                sumR += pij * base_reward[j];
                sumD += pij * delta_reward[j];
            }
            penalty_weight[a][i] = sumC;
            reward_weight[a][i]  = sumR;
            drift_weight[a][i]   = sumD;
        }
    }

    static double p_prev[MAX_N], p_new[MAX_N];
    static int action_seq[MAX_T];
    static double score_immediate[MAX_M];
    static double p1[MAX_N], p2[MAX_N];

    // Initial state distribution: all probability mass on state 0
    for (int i = 0; i < N; ++i) p_prev[i] = 0.0;
    if (N > 0) p_prev[0] = 1.0;

    int prev_action = 0;

    if (L == 0) {
        // Case L = 0: reward does not drift over time
        for (int t = 1; t <= T; ++t) {
            int remaining = T - t + 1;

            double best1_score = NEG_INF;
            int best1_action = 0;

            double top_scores[K_MAX];
            int top_actions[K_MAX];
            int K_TOP = (M < K_MAX ? M : K_MAX);
            for (int k = 0; k < K_MAX; ++k) {
                top_scores[k] = NEG_INF;
                top_actions[k] = 0;
            }

            // 1. Single-step score + global Top-K
            for (int a = 0; a < M; ++a) {
                double ER = 0.0;
                for (int i = 0; i < N; ++i) {
                    ER += p_prev[i] * reward_weight[a][i];
                }

                double penalty = 0.0;
                if (Type == 1 && a != prev_action) {
                    for (int i = 0; i < N; ++i) {
                        penalty += p_prev[i] * penalty_weight[a][i];
                    }
                }

                double score = ER - penalty;
                score_immediate[a] = score;

                if (score > best1_score ||
                    (fabs(score - best1_score) < 1e-9 && a == prev_action)) {
                    best1_score = score;
                    best1_action = a;
                }

                if (K_TOP > 0 && score > top_scores[K_TOP - 1]) {
                    int pos = K_TOP - 1;
                    while (pos > 0 && score > top_scores[pos - 1]) {
                        top_scores[pos] = top_scores[pos - 1];
                        top_actions[pos] = top_actions[pos - 1];
                        --pos;
                    }
                    top_scores[pos] = score;
                    top_actions[pos] = a;
                }
            }

            // 2. Candidate set: {prev_action, 0} ∪ Top-K
            int candidates[CAND_MAX];
            int cand_cnt = 0;

            #define ADD_CAND(aid) \
                do { \
                    int _a = (aid); \
                    if (_a < 0 || _a >= M) break; \
                    int _exists = 0; \
                    for (int _i = 0; _i < cand_cnt; ++_i) \
                        if (candidates[_i] == _a) { _exists = 1; break; } \
                    if (!_exists && cand_cnt < CAND_MAX) \
                        candidates[cand_cnt++] = _a; \
                } while (0)

            ADD_CAND(prev_action);
            ADD_CAND(0);
            for (int k = 0; k < K_TOP; ++k) {
                ADD_CAND(top_actions[k]);
            }
            if (cand_cnt == 0) {
                candidates[cand_cnt++] = prev_action;
            }

            #undef ADD_CAND

            int chosen_action;

            if (remaining == 1) {
                // Last minute: greedy on current step only
                chosen_action = best1_action;

            } else if (remaining == 2) {
                // 3. Two-step lookahead over candidates (a1, a2)
                double best_two_score = NEG_INF;
                int best_two_action = best1_action;

                for (int idx1 = 0; idx1 < cand_cnt; ++idx1) {
                    int a1 = candidates[idx1];
                    double s1 = score_immediate[a1];

                    // p1 = p_prev * P[a1]
                    for (int j = 0; j < N; ++j) p1[j] = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double pi = p_prev[i];
                        if (pi == 0.0) continue;
                        const double *row = P[a1][i];
                        for (int j = 0; j < N; ++j) {
                            p1[j] += pi * row[j];
                        }
                    }

                    double best_next = NEG_INF;
                    for (int idx2 = 0; idx2 < cand_cnt; ++idx2) {
                        int a2 = candidates[idx2];
                        double ER2 = 0.0;
                        for (int i = 0; i < N; ++i) {
                            ER2 += p1[i] * reward_weight[a2][i];
                        }
                        double penalty2 = 0.0;
                        if (Type == 1 && a2 != a1) {
                            for (int i = 0; i < N; ++i) {
                                penalty2 += p1[i] * penalty_weight[a2][i];
                            }
                        }
                        double s2 = ER2 - penalty2;
                        if (s2 > best_next) best_next = s2;
                    }

                    double total = s1 + best_next;
                    if (total > best_two_score ||
                        (fabs(total - best_two_score) < 1e-9 && a1 == prev_action)) {
                        best_two_score = total;
                        best_two_action = a1;
                    }
                }

                chosen_action = best_two_action;

            } else {
                // 4. Three-step lookahead over candidates (a1, a2, a3)
                double best_three_score = NEG_INF;
                int best_three_action = best1_action;

                for (int idx1 = 0; idx1 < cand_cnt; ++idx1) {
                    int a1 = candidates[idx1];
                    double s1 = score_immediate[a1];

                    // p1 = p_prev * P[a1]
                    for (int j = 0; j < N; ++j) p1[j] = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double pi = p_prev[i];
                        if (pi == 0.0) continue;
                        const double *row1 = P[a1][i];
                        for (int j = 0; j < N; ++j) {
                            p1[j] += pi * row1[j];
                        }
                    }

                    for (int idx2 = 0; idx2 < cand_cnt; ++idx2) {
                        int a2 = candidates[idx2];

                        // 第二步得分 s2
                        double ER2 = 0.0;
                        for (int i = 0; i < N; ++i) {
                            ER2 += p1[i] * reward_weight[a2][i];
                        }
                        double penalty2 = 0.0;
                        if (Type == 1 && a2 != a1) {
                            for (int i = 0; i < N; ++i) {
                                penalty2 += p1[i] * penalty_weight[a2][i];
                            }
                        }
                        double s2 = ER2 - penalty2;

                        // p2 = p1 * P[a2]
                        for (int j = 0; j < N; ++j) p2[j] = 0.0;
                        for (int i = 0; i < N; ++i) {
                            double pi1 = p1[i];
                            if (pi1 == 0.0) continue;
                            const double *row2 = P[a2][i];
                            for (int j = 0; j < N; ++j) {
                                p2[j] += pi1 * row2[j];
                            }
                        }

                        // Third step: best s3 over candidates
                        double best3 = NEG_INF;
                        for (int idx3 = 0; idx3 < cand_cnt; ++idx3) {
                            int a3 = candidates[idx3];
                            double ER3 = 0.0;
                            for (int i = 0; i < N; ++i) {
                                ER3 += p2[i] * reward_weight[a3][i];
                            }
                            double penalty3 = 0.0;
                            if (Type == 1 && a3 != a2) {
                                for (int i = 0; i < N; ++i) {
                                    penalty3 += p2[i] * penalty_weight[a3][i];
                                }
                            }
                            double s3 = ER3 - penalty3;
                            if (s3 > best3) best3 = s3;
                        }

                        double total = s1 + s2 + best3;
                        if (total > best_three_score ||
                            (fabs(total - best_three_score) < 1e-9 && a1 == prev_action)) {
                            best_three_score = total;
                            best_three_action = a1;
                        }
                    }
                }

                chosen_action = best_three_action;
            }

            // 5. Update distribution with chosen action
            for (int j = 0; j < N; ++j) p_new[j] = 0.0;
            for (int i = 0; i < N; ++i) {
                double pi = p_prev[i];
                if (pi == 0.0) continue;
                const double *row = P[chosen_action][i];
                for (int j = 0; j < N; ++j) {
                    p_new[j] += pi * row[j];
                }
            }

            action_seq[t - 1] = chosen_action;
            for (int j = 0; j < N; ++j) p_prev[j] = p_new[j];
            prev_action = chosen_action;
        }
    } else {
        // Case L > 0: reward drifts over time with cosine
        const double two_pi_over_L = 2.0 * PI / (double)L;

        for (int t = 1; t <= T; ++t) {
            double w = cos(two_pi_over_L * (double)t);

            double best1_score = NEG_INF;
            int best1_action = 0;

            double top_scores[K_MAX];
            int top_actions[K_MAX];
            int K_TOP = (M < K_MAX ? M : K_MAX);
            for (int k = 0; k < K_MAX; ++k) {
                top_scores[k] = NEG_INF;
                top_actions[k] = 0;
            }

            double sumP = 0.0;
            for (int i = 0; i < N; ++i) sumP += p_prev[i];

            // 1. Single-step score + Top-K
            for (int a = 0; a < M; ++a) {
                double drift_expect = 0.0;
                for (int i = 0; i < N; ++i) {
                    drift_expect += p_prev[i] * drift_weight[a][i];
                }
                double ER = mu * sumP + w * drift_expect;

                double penalty = 0.0;
                if (Type == 1 && a != prev_action) {
                    for (int i = 0; i < N; ++i) {
                        penalty += p_prev[i] * penalty_weight[a][i];
                    }
                }
                double score = ER - penalty;
                score_immediate[a] = score;

                if (score > best1_score ||
                    (fabs(score - best1_score) < 1e-9 && a == prev_action)) {
                    best1_score = score;
                    best1_action = a;
                }

                if (K_TOP > 0 && score > top_scores[K_TOP - 1]) {
                    int pos = K_TOP - 1;
                    while (pos > 0 && score > top_scores[pos - 1]) {
                        top_scores[pos] = top_scores[pos - 1];
                        top_actions[pos] = top_actions[pos - 1];
                        --pos;
                    }
                    top_scores[pos] = score;
                    top_actions[pos] = a;
                }
            }

            // Candidate set
            int candidates[CAND_MAX];
            int cand_cnt = 0;

            #define ADD_CAND(aid) \
                do { \
                    int _a = (aid); \
                    if (_a < 0 || _a >= M) break; \
                    int _exists = 0; \
                    for (int _i = 0; _i < cand_cnt; ++_i) \
                        if (candidates[_i] == _a) { _exists = 1; break; } \
                    if (!_exists && cand_cnt < CAND_MAX) \
                        candidates[cand_cnt++] = _a; \
                } while (0)

            ADD_CAND(prev_action);
            ADD_CAND(0);
            for (int k = 0; k < K_TOP; ++k) {
                ADD_CAND(top_actions[k]);
            }
            if (cand_cnt == 0) {
                candidates[cand_cnt++] = prev_action;
            }

            #undef ADD_CAND

            int chosen_action;
            if (t == T) {
                chosen_action = best1_action;
            } else {
                // Two-step lookahead over candidate set
                double best_two_score = NEG_INF;
                int best_two_action = best1_action;

                double w_next = cos(two_pi_over_L * (double)(t + 1));

                for (int idx1 = 0; idx1 < cand_cnt; ++idx1) {
                    int a1 = candidates[idx1];
                    double s1 = score_immediate[a1];

                    // p1 = p_prev * P[a1]
                    for (int j = 0; j < N; ++j) p1[j] = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double pi = p_prev[i];
                        if (pi == 0.0) continue;
                        const double *row = P[a1][i];
                        for (int j = 0; j < N; ++j) {
                            p1[j] += pi * row[j];
                        }
                    }

                    double sumP1 = 0.0;
                    for (int i = 0; i < N; ++i) sumP1 += p1[i];

                    double best_next = NEG_INF;
                    for (int idx2 = 0; idx2 < cand_cnt; ++idx2) {
                        int a2 = candidates[idx2];
                        double drift_expect2 = 0.0;
                        for (int i = 0; i < N; ++i) {
                            drift_expect2 += p1[i] * drift_weight[a2][i];
                        }
                        double ER2 = mu * sumP1 + w_next * drift_expect2;

                        double penalty2 = 0.0;
                        if (Type == 1 && a2 != a1) {
                            for (int i = 0; i < N; ++i) {
                                penalty2 += p1[i] * penalty_weight[a2][i];
                            }
                        }
                        double s2 = ER2 - penalty2;
                        if (s2 > best_next) best_next = s2;
                    }

                    double total = s1 + best_next;
                    if (total > best_two_score ||
                        (fabs(total - best_two_score) < 1e-9 && a1 == prev_action)) {
                        best_two_score = total;
                        best_two_action = a1;
                    }
                }

                chosen_action = best_two_action;
            }

            // Update distribution
            for (int j = 0; j < N; ++j) p_new[j] = 0.0;
            for (int i = 0; i < N; ++i) {
                double pi = p_prev[i];
                if (pi == 0.0) continue;
                const double *row = P[chosen_action][i];
                for (int j = 0; j < N; ++j) {
                    p_new[j] += pi * row[j];
                }
            }

            action_seq[t - 1] = chosen_action;
            for (int j = 0; j < N; ++j) p_prev[j] = p_new[j];
            prev_action = chosen_action;
        }
    }

    // Compare heuristic sequence with always-0 baseline using eval_sequence
    static int all_zero[MAX_T];
    for (int t = 0; t < T; ++t) all_zero[t] = 0;

    double score_heur = eval_sequence(T, N, M, L, Type, P, base_reward, penalty_matrix, action_seq);
    double score_const0 = eval_sequence(T, N, M, L, Type, P, base_reward, penalty_matrix, all_zero);

    if (score_const0 > score_heur) {
        for (int t = 0; t < T; ++t) {
            action_seq[t] = 0;
        }
    }

    // Output sequence
    printf("[");
    for (int t = 0; t < T; ++t) {
        if (t) printf(", ");
        printf("%d", action_seq[t]);
    }
    printf("]\n");

    return 0;
}
