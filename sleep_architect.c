#include <stdio.h>
#include <math.h>

#define MAX_T 10005
#define MAX_N 40
#define MAX_M 500

int main(void) {
    int T, N, M, L, Type;
    if (scanf("%d %d %d %d %d", &T, &N, &M, &L, &Type) != 5) {
        return 0;
    }

    static double base_reward[MAX_N];
    static double penalty_matrix[MAX_N][MAX_N];
    static double P[MAX_M][MAX_N][MAX_N];

    // 行 2：基础奖励（题面是整数，这里直接读成 double）
    for (int i = 0; i < N; ++i) {
        if (scanf("%lf", &base_reward[i]) != 1) return 0;
    }

    // N×N 切歌惩罚矩阵
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (scanf("%lf", &penalty_matrix[i][j]) != 1) return 0;
        }
    }

    // M 个 N×N 转移矩阵
    for (int a = 0; a < M; ++a) {
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (scanf("%lf", &P[a][i][j]) != 1) return 0;
            }
        }
    }

    // 计算平均奖励 μ
    double mu = 0.0;
    for (int i = 0; i < N; ++i) mu += base_reward[i];
    if (N > 0) mu /= (double)N;

    // 预计算加速：
    // penalty_weight[a][i] = sum_j P[a][i][j] * C[i][j]
    // reward_weight[a][i]  = sum_j P[a][i][j] * base_reward[j]
    // drift_weight[a][i]   = sum_j P[a][i][j] * (base_reward[j] - mu)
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
    static double score2_buf[MAX_M];

    // 初始分布：全部在状态 0
    for (int i = 0; i < N; ++i) p_prev[i] = 0.0;
    if (N > 0) p_prev[0] = 1.0;

    int prev_action = 0;   // t=1 时假定上一首歌是 0

    const double PI = 3.14159265358979323846;
    const double NEG_INF = -1e100;
    const int K_MAX = 6;   // Top-K 上限

    if (L == 0) {
        // L = 0：奖励常数，不随时间漂移
        // Basic 组 T ≤ 50，这里放宽到 T ≤ 200 时用 3 步前瞻，仍然非常安全
        int use_three_step = (T <= 200);

        for (int t = 1; t <= T; ++t) {
            int remaining = T - t + 1; // 剩余步数（含当前）

            double best1_score = NEG_INF;
            int best1_action = 0;

            double top_scores[K_MAX];
            int top_actions[K_MAX];
            int K_TOP = (M < K_MAX ? M : K_MAX);
            for (int k = 0; k < K_MAX; ++k) {
                top_scores[k] = NEG_INF;
                top_actions[k] = 0;
            }

            // 1. 对当前分布做一轮单步打分，并选出 Top-K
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

                // 单步最优（平分时偏向保持上一首）
                if (score > best1_score ||
                    (fabs(score - best1_score) < 1e-9 && a == prev_action)) {
                    best1_score = score;
                    best1_action = a;
                }

                // 插入 Top-K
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

            int chosen_action;

            if (remaining == 1) {
                // 最后 1 分钟：只看当前
                chosen_action = best1_action;

            } else if (!use_three_step || remaining == 2) {
                // 2. 两步前瞻（和你原来的一样，只是 K_TOP 自适应）
                double best_two_score = NEG_INF;
                int best_two_action = best1_action; // fallback

                int cand_count = K_TOP;

                for (int idx1 = 0; idx1 < cand_count; ++idx1) {
                    if (top_scores[idx1] <= NEG_INF / 2) continue;
                    int a1 = top_actions[idx1];
                    double score1 = score_immediate[a1];

                    // 用 a1 推一次转移，得到 p1
                    for (int j = 0; j < N; ++j) p1[j] = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double pi = p_prev[i];
                        if (pi == 0.0) continue;
                        double *row = P[a1][i];
                        for (int j = 0; j < N; ++j) {
                            p1[j] += pi * row[j];
                        }
                    }

                    // 在 p1 下再从 Top-K 里选 a2，使下一分钟即时得分最大
                    double best_next_score = NEG_INF;
                    for (int idx2 = 0; idx2 < cand_count; ++idx2) {
                        int a2 = top_actions[idx2];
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
                        double score2 = ER2 - penalty2;
                        if (score2 > best_next_score) {
                            best_next_score = score2;
                        }
                    }

                    double two_score = score1 + best_next_score;
                    if (two_score > best_two_score ||
                        (fabs(two_score - best_two_score) < 1e-9 && a1 == prev_action)) {
                        best_two_score = two_score;
                        best_two_action = a1;
                    }
                }

                chosen_action = best_two_action;

            } else {
                // 3. 三步前瞻：在 Top-K 上做 (a1, a2, a3) 搜索
                double best_three_score = NEG_INF;
                int best_three_action = best1_action; // fallback

                int cand1 = K_TOP;
                for (int idx1 = 0; idx1 < cand1; ++idx1) {
                    if (top_scores[idx1] <= NEG_INF / 2) continue;
                    int a1 = top_actions[idx1];
                    double s1 = score_immediate[a1];

                    // 分布 p_prev 经 a1 之后的分布 p1
                    for (int j = 0; j < N; ++j) p1[j] = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double pi = p_prev[i];
                        if (pi == 0.0) continue;
                        double *row = P[a1][i];
                        for (int j = 0; j < N; ++j) {
                            p1[j] += pi * row[j];
                        }
                    }

                    // 计算第二步在 p1 下的所有动作得分，并抽取 Top-K2
                    double top2_scores[K_MAX];
                    int top2_actions[K_MAX];
                    for (int k = 0; k < K_MAX; ++k) {
                        top2_scores[k] = NEG_INF;
                        top2_actions[k] = 0;
                    }

                    for (int a2 = 0; a2 < M; ++a2) {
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
                        score2_buf[a2] = s2;

                        if (K_TOP > 0 && s2 > top2_scores[K_TOP - 1]) {
                            int pos = K_TOP - 1;
                            while (pos > 0 && s2 > top2_scores[pos - 1]) {
                                top2_scores[pos] = top2_scores[pos - 1];
                                top2_actions[pos] = top2_actions[pos - 1];
                                --pos;
                            }
                            top2_scores[pos] = s2;
                            top2_actions[pos] = a2;
                        }
                    }

                    int cand2 = K_TOP;
                    for (int idx2 = 0; idx2 < cand2; ++idx2) {
                        if (top2_scores[idx2] <= NEG_INF / 2) continue;
                        int a2 = top2_actions[idx2];
                        double s2 = score2_buf[a2];

                        // 分布 p1 经 a2 之后的分布 p2
                        for (int j = 0; j < N; ++j) p2[j] = 0.0;
                        for (int i = 0; i < N; ++i) {
                            double pi = p1[i];
                            if (pi == 0.0) continue;
                            double *row2 = P[a2][i];
                            for (int j = 0; j < N; ++j) {
                                p2[j] += pi * row2[j];
                            }
                        }

                        // 第三步：在 p2 下扫描所有动作，取即时得分最大者
                        double best3 = NEG_INF;
                        for (int a3 = 0; a3 < M; ++a3) {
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

            // 4. 用最终选择的动作更新分布
            for (int j = 0; j < N; ++j) p_new[j] = 0.0;
            for (int i = 0; i < N; ++i) {
                double pi = p_prev[i];
                if (pi == 0.0) continue;
                double *row = P[chosen_action][i];
                for (int j = 0; j < N; ++j) {
                    p_new[j] += pi * row[j];
                }
            }

            action_seq[t - 1] = chosen_action;
            for (int j = 0; j < N; ++j) p_prev[j] = p_new[j];
            prev_action = chosen_action;
        }
    } else {
        // L > 0：奖励随时间做 cos 漂移（Ultimate 组）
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

            // 单步打分 + Top-K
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

            int chosen_action;
            if (t == T) {
                chosen_action = best1_action;
            } else {
                double best_two_score = NEG_INF;
                int best_two_action = best1_action;

                int cand_count = K_TOP;
                double w_next = cos(two_pi_over_L * (double)(t + 1));

                for (int idx1 = 0; idx1 < cand_count; ++idx1) {
                    if (top_scores[idx1] <= NEG_INF / 2) continue;
                    int a1 = top_actions[idx1];
                    double score1 = score_immediate[a1];

                    // 用 a1 推一次转移
                    for (int j = 0; j < N; ++j) p1[j] = 0.0;
                    for (int i = 0; i < N; ++i) {
                        double pi = p_prev[i];
                        if (pi == 0.0) continue;
                        double *row = P[a1][i];
                        for (int j = 0; j < N; ++j) {
                            p1[j] += pi * row[j];
                        }
                    }

                    double sumP1 = 0.0;
                    for (int i = 0; i < N; ++i) sumP1 += p1[i];

                    // 在 t+1，用 p1 评估下一分钟的最佳动作
                    double best_next_score = NEG_INF;
                    for (int idx2 = 0; idx2 < cand_count; ++idx2) {
                        int a2 = top_actions[idx2];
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
                        double score2 = ER2 - penalty2;
                        if (score2 > best_next_score) {
                            best_next_score = score2;
                        }
                    }

                    double two_score = score1 + best_next_score;
                    if (two_score > best_two_score ||
                        (fabs(two_score - best_two_score) < 1e-9 && a1 == prev_action)) {
                        best_two_score = two_score;
                        best_two_action = a1;
                    }
                }

                chosen_action = best_two_action;
            }

            // 更新分布
            for (int j = 0; j < N; ++j) p_new[j] = 0.0;
            for (int i = 0; i < N; ++i) {
                double pi = p_prev[i];
                if (pi == 0.0) continue;
                double *row = P[chosen_action][i];
                for (int j = 0; j < N; ++j) {
                    p_new[j] += pi * row[j];
                }
            }

            action_seq[t - 1] = chosen_action;
            for (int j = 0; j < N; ++j) p_prev[j] = p_new[j];
            prev_action = chosen_action;
        }
    }

    // 输出完整播放序列，按新版题面要求加上中括号和逗号+空格
    printf("[");
    for (int t = 0; t < T; ++t) {
        if (t) printf(", ");
        printf("%d", action_seq[t]);
    }
    printf("]\n");

    return 0;
}