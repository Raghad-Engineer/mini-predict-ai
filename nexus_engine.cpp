#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

struct Vocab {
    std::string id_to_char;
    std::unordered_map<char, int> char_to_id;

    explicit Vocab(const std::string& text) {
        for (char c : text) {
            if (!char_to_id.contains(c)) {
                char_to_id[c] = static_cast<int>(id_to_char.size());
                id_to_char.push_back(c);
            }
        }
    }

    int size() const { return static_cast<int>(id_to_char.size()); }
};

struct Tensor {
    std::vector<float> data;
    std::vector<float> grad;
    std::vector<float> m;
    std::vector<float> v;

    Tensor() = default;
    explicit Tensor(size_t n) : data(n, 0.0f), grad(n, 0.0f), m(n, 0.0f), v(n, 0.0f) {}
    void zero_grad() { std::fill(grad.begin(), grad.end(), 0.0f); }
};

class AdamW {
public:
    AdamW(float lr, float b1 = 0.9f, float b2 = 0.999f, float eps = 1e-8f, float wd = 0.01f)
        : lr_(lr), b1_(b1), b2_(b2), eps_(eps), wd_(wd) {}

    void step(std::vector<Tensor*>& params, float clip_norm = 5.0f) {
        ++t_;
        float sq = 0.0f;
        for (auto* p : params) {
            for (float g : p->grad) sq += g * g;
        }
        float norm = std::sqrt(sq);
        float scale = (norm > clip_norm) ? (clip_norm / (norm + 1e-6f)) : 1.0f;
        const float bc1 = 1.0f - std::pow(b1_, static_cast<float>(t_));
        const float bc2 = 1.0f - std::pow(b2_, static_cast<float>(t_));

        for (auto* p : params) {
            for (size_t i = 0; i < p->data.size(); ++i) {
                float g = p->grad[i] * scale;
                p->m[i] = b1_ * p->m[i] + (1.0f - b1_) * g;
                p->v[i] = b2_ * p->v[i] + (1.0f - b2_) * g * g;
                float m_hat = p->m[i] / bc1;
                float v_hat = p->v[i] / bc2;
                p->data[i] -= lr_ * (m_hat / (std::sqrt(v_hat) + eps_) + wd_ * p->data[i]);
            }
        }
    }

private:
    float lr_, b1_, b2_, eps_, wd_;
    int t_{0};
};

struct ForwardCache {
    int L{0};
    std::vector<int> inp;
    std::vector<std::vector<float>> x0, ln1_out, q, k, v, att_ctx, x1, ln2_out, mlp_pre, mlp_act, x2, ln_f_out, logits;
    std::vector<float> ln1_inv, ln2_inv, lnf_inv;
    std::vector<std::vector<std::vector<float>>> att;
};

struct NextTokenPrediction {
    char ch{' '};
    float prob{0.0f};
};

class PinkTransformer {
public:
    PinkTransformer(int vocab_size, int d_model, int n_heads, int ctx_len, uint32_t seed = 42)
        : V_(vocab_size),
          D_(d_model),
          H_(n_heads),
          HD_(d_model / n_heads),
          T_(ctx_len),
          FF_(d_model * 2),
          rng_(seed),
          tok_emb_(V_ * D_),
          pos_emb_(T_ * D_),
          ln1_g_(D_),
          ln1_b_(D_),
          wq_(D_ * D_),
          wk_(D_ * D_),
          wv_(D_ * D_),
          wo_(D_ * D_),
          ln2_g_(D_),
          ln2_b_(D_),
          w1_(D_ * FF_),
          b1_(FF_),
          w2_(FF_ * D_),
          b2_(D_),
          lnf_g_(D_),
          lnf_b_(D_),
          lm_head_(D_ * V_) {
        std::normal_distribution<float> dist(0.0f, 0.08f);
        auto fill = [&](Tensor& t) {
            for (float& x : t.data) x = dist(rng_);
        };
        fill(tok_emb_);
        fill(pos_emb_);
        fill(wq_);
        fill(wk_);
        fill(wv_);
        fill(wo_);
        fill(w1_);
        fill(w2_);
        fill(lm_head_);
        std::fill(ln1_g_.data.begin(), ln1_g_.data.end(), 1.0f);
        std::fill(ln2_g_.data.begin(), ln2_g_.data.end(), 1.0f);
        std::fill(lnf_g_.data.begin(), lnf_g_.data.end(), 1.0f);
    }

    std::vector<Tensor*> parameters() {
        return {&tok_emb_, &pos_emb_, &ln1_g_, &ln1_b_, &wq_, &wk_, &wv_, &wo_,
                &ln2_g_, &ln2_b_, &w1_, &b1_, &w2_, &b2_, &lnf_g_, &lnf_b_, &lm_head_};
    }

    void zero_grad() {
        for (auto* p : parameters()) p->zero_grad();
    }

    ForwardCache forward(const std::vector<int>& inp) const {
        ForwardCache c;
        c.L = static_cast<int>(inp.size());
        c.inp = inp;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD_));

        c.x0.assign(c.L, std::vector<float>(D_, 0.0f));
        for (int t = 0; t < c.L; ++t) {
            for (int d = 0; d < D_; ++d) {
                c.x0[t][d] = tok_emb_.data[inp[t] * D_ + d] + pos_emb_.data[t * D_ + d];
            }
        }

        layernorm_forward(c.x0, ln1_g_.data, ln1_b_.data, c.ln1_out, c.ln1_inv);

        c.q.assign(c.L, std::vector<float>(D_, 0.0f));
        c.k.assign(c.L, std::vector<float>(D_, 0.0f));
        c.v.assign(c.L, std::vector<float>(D_, 0.0f));
        for (int t = 0; t < c.L; ++t) {
            for (int o = 0; o < D_; ++o) {
                float sq = 0.0f, sk = 0.0f, sv = 0.0f;
                for (int i = 0; i < D_; ++i) {
                    float xi = c.ln1_out[t][i];
                    sq += xi * wq_.data[i * D_ + o];
                    sk += xi * wk_.data[i * D_ + o];
                    sv += xi * wv_.data[i * D_ + o];
                }
                c.q[t][o] = sq;
                c.k[t][o] = sk;
                c.v[t][o] = sv;
            }
        }

        c.att.assign(H_, std::vector<std::vector<float>>(c.L));
        c.att_ctx.assign(c.L, std::vector<float>(D_, 0.0f));
        for (int h = 0; h < H_; ++h) {
            int off = h * HD_;
            for (int t = 0; t < c.L; ++t) {
                std::vector<float> scores(t + 1, 0.0f);
                for (int s = 0; s <= t; ++s) {
                    float dot = 0.0f;
                    for (int d = 0; d < HD_; ++d) dot += c.q[t][off + d] * c.k[s][off + d];
                    scores[s] = dot * inv_sqrt_hd;
                }
                c.att[h][t] = softmax(scores);
                for (int s = 0; s <= t; ++s) {
                    float a = c.att[h][t][s];
                    for (int d = 0; d < HD_; ++d) c.att_ctx[t][off + d] += a * c.v[s][off + d];
                }
            }
        }

        c.x1 = c.x0;
        for (int t = 0; t < c.L; ++t) {
            for (int o = 0; o < D_; ++o) {
                float acc = 0.0f;
                for (int i = 0; i < D_; ++i) acc += c.att_ctx[t][i] * wo_.data[i * D_ + o];
                c.x1[t][o] += acc;
            }
        }

        layernorm_forward(c.x1, ln2_g_.data, ln2_b_.data, c.ln2_out, c.ln2_inv);

        c.mlp_pre.assign(c.L, std::vector<float>(FF_, 0.0f));
        c.mlp_act.assign(c.L, std::vector<float>(FF_, 0.0f));
        c.x2 = c.x1;
        for (int t = 0; t < c.L; ++t) {
            for (int j = 0; j < FF_; ++j) {
                float acc = b1_.data[j];
                for (int i = 0; i < D_; ++i) acc += c.ln2_out[t][i] * w1_.data[i * FF_ + j];
                c.mlp_pre[t][j] = acc;
                c.mlp_act[t][j] = gelu(acc);
            }
            for (int o = 0; o < D_; ++o) {
                float acc = b2_.data[o];
                for (int j = 0; j < FF_; ++j) acc += c.mlp_act[t][j] * w2_.data[j * D_ + o];
                c.x2[t][o] += acc;
            }
        }

        layernorm_forward(c.x2, lnf_g_.data, lnf_b_.data, c.ln_f_out, c.lnf_inv);

        c.logits.assign(c.L, std::vector<float>(V_, 0.0f));
        for (int t = 0; t < c.L; ++t) {
            for (int v = 0; v < V_; ++v) {
                float acc = 0.0f;
                for (int d = 0; d < D_; ++d) acc += c.ln_f_out[t][d] * lm_head_.data[d * V_ + v];
                c.logits[t][v] = acc;
            }
        }
        return c;
    }

    float backward(const ForwardCache& c, const std::vector<int>& targets) {
        const int L = c.L;
        const float inv_L = 1.0f / static_cast<float>(L);
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD_));

        float loss = 0.0f;
        std::vector<std::vector<float>> dlnf_out(L, std::vector<float>(D_, 0.0f));
        for (int t = 0; t < L; ++t) {
            auto probs = softmax(c.logits[t]);
            loss -= std::log(std::max(probs[targets[t]], 1e-7f));
            probs[targets[t]] -= 1.0f;
            for (float& g : probs) g *= inv_L;
            for (int d = 0; d < D_; ++d) {
                for (int v = 0; v < V_; ++v) {
                    dlnf_out[t][d] += probs[v] * lm_head_.data[d * V_ + v];
                    lm_head_.grad[d * V_ + v] += c.ln_f_out[t][d] * probs[v];
                }
            }
        }

        auto dx2 = layernorm_backward(dlnf_out, c.x2, lnf_g_, lnf_b_, c.lnf_inv);
        std::vector<std::vector<float>> dx1 = dx2;
        std::vector<std::vector<float>> dln2_out(L, std::vector<float>(D_, 0.0f));
        for (int t = 0; t < L; ++t) {
            std::vector<float> dact(FF_, 0.0f);
            for (int o = 0; o < D_; ++o) {
                b2_.grad[o] += dx2[t][o];
                for (int j = 0; j < FF_; ++j) {
                    dact[j] += dx2[t][o] * w2_.data[j * D_ + o];
                    w2_.grad[j * D_ + o] += c.mlp_act[t][j] * dx2[t][o];
                }
            }
            for (int j = 0; j < FF_; ++j) {
                float dpre = dact[j] * gelu_grad(c.mlp_pre[t][j]);
                b1_.grad[j] += dpre;
                for (int i = 0; i < D_; ++i) {
                    dln2_out[t][i] += dpre * w1_.data[i * FF_ + j];
                    w1_.grad[i * FF_ + j] += c.ln2_out[t][i] * dpre;
                }
            }
        }

        auto dx1_ln = layernorm_backward(dln2_out, c.x1, ln2_g_, ln2_b_, c.ln2_inv);
        for (int t = 0; t < L; ++t) {
            for (int d = 0; d < D_; ++d) dx1[t][d] += dx1_ln[t][d];
        }

        std::vector<std::vector<float>> dx0 = dx1;
        std::vector<std::vector<float>> datt_ctx(L, std::vector<float>(D_, 0.0f));
        for (int t = 0; t < L; ++t) {
            for (int o = 0; o < D_; ++o) {
                for (int i = 0; i < D_; ++i) {
                    datt_ctx[t][i] += dx1[t][o] * wo_.data[i * D_ + o];
                    wo_.grad[i * D_ + o] += c.att_ctx[t][i] * dx1[t][o];
                }
            }
        }

        std::vector<std::vector<float>> dq(L, std::vector<float>(D_, 0.0f));
        std::vector<std::vector<float>> dk(L, std::vector<float>(D_, 0.0f));
        std::vector<std::vector<float>> dv(L, std::vector<float>(D_, 0.0f));
        for (int h = 0; h < H_; ++h) {
            int off = h * HD_;
            for (int t = 0; t < L; ++t) {
                std::vector<float> datt(t + 1, 0.0f);
                for (int s = 0; s <= t; ++s) {
                    float a = c.att[h][t][s];
                    for (int d = 0; d < HD_; ++d) {
                        dv[s][off + d] += a * datt_ctx[t][off + d];
                        datt[s] += datt_ctx[t][off + d] * c.v[s][off + d];
                    }
                }
                float dot_a = 0.0f;
                for (int s = 0; s <= t; ++s) dot_a += c.att[h][t][s] * datt[s];
                for (int s = 0; s <= t; ++s) {
                    float ds = c.att[h][t][s] * (datt[s] - dot_a) * inv_sqrt_hd;
                    for (int d = 0; d < HD_; ++d) {
                        dq[t][off + d] += ds * c.k[s][off + d];
                        dk[s][off + d] += ds * c.q[t][off + d];
                    }
                }
            }
        }

        std::vector<std::vector<float>> dln1_out(L, std::vector<float>(D_, 0.0f));
        for (int t = 0; t < L; ++t) {
            for (int o = 0; o < D_; ++o) {
                for (int i = 0; i < D_; ++i) {
                    float xi = c.ln1_out[t][i];
                    dln1_out[t][i] += dq[t][o] * wq_.data[i * D_ + o] +
                                      dk[t][o] * wk_.data[i * D_ + o] +
                                      dv[t][o] * wv_.data[i * D_ + o];
                    wq_.grad[i * D_ + o] += xi * dq[t][o];
                    wk_.grad[i * D_ + o] += xi * dk[t][o];
                    wv_.grad[i * D_ + o] += xi * dv[t][o];
                }
            }
        }

        auto dx0_ln = layernorm_backward(dln1_out, c.x0, ln1_g_, ln1_b_, c.ln1_inv);
        for (int t = 0; t < L; ++t) {
            for (int d = 0; d < D_; ++d) {
                float g = dx0[t][d] + dx0_ln[t][d];
                tok_emb_.grad[c.inp[t] * D_ + d] += g;
                pos_emb_.grad[t * D_ + d] += g;
            }
        }
        return loss * inv_L;
    }

    std::vector<int> encode_prompt(const Vocab& vocab, const std::string& prompt) const {
        std::vector<int> ctx;
        for (char raw : prompt) {
            char ch = static_cast<char>(std::tolower(static_cast<unsigned char>(raw)));
            if (vocab.char_to_id.contains(ch)) ctx.push_back(vocab.char_to_id.at(ch));
        }
        if (ctx.empty()) ctx.push_back(0);
        if (static_cast<int>(ctx.size()) > T_) {
            ctx.erase(ctx.begin(), ctx.end() - T_);
        }
        return ctx;
    }

    std::vector<NextTokenPrediction> predict_next(const Vocab& vocab, const std::string& prompt,
                                                  float temperature, int top_n = 5) const {
        auto ctx = encode_prompt(vocab, prompt);
        auto cache = forward(ctx);
        auto logits = cache.logits.back();
        float temp = std::max(temperature, 0.05f);
        for (float& l : logits) l /= temp;
        auto probs = softmax(logits);

        std::vector<int> idx(V_);
        std::iota(idx.begin(), idx.end(), 0);
        int k = std::clamp(top_n, 1, V_);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return probs[a] > probs[b]; });

        std::vector<NextTokenPrediction> res;
        res.reserve(k);
        for (int i = 0; i < k; ++i) {
            res.push_back({vocab.id_to_char[idx[i]], probs[idx[i]]});
        }
        return res;
    }

    float sequence_surprisal(const Vocab& vocab, const std::string& text) const {
        std::vector<int> ids;
        for (char raw : text) {
            char ch = static_cast<char>(std::tolower(static_cast<unsigned char>(raw)));
            if (vocab.char_to_id.contains(ch)) ids.push_back(vocab.char_to_id.at(ch));
        }
        if (ids.size() < 2) return 0.0f;
        float nll = 0.0f;
        int steps = 0;
        for (size_t i = 1; i < ids.size(); ++i) {
            size_t start = (i > static_cast<size_t>(T_)) ? (i - T_) : 0;
            std::vector<int> win(ids.begin() + start, ids.begin() + i);
            auto cache = forward(win);
            auto probs = softmax(cache.logits.back());
            nll -= std::log(std::max(probs[ids[i]], 1e-7f));
            ++steps;
        }
        return nll / std::max(1, steps);
    }

    std::string generate(const Vocab& vocab, const std::string& prompt,
                         int max_new, float temperature, int top_k) {
        auto ctx = encode_prompt(vocab, prompt);
        std::string out;
        for (int id : ctx) out.push_back(vocab.id_to_char[id]);

        for (int step = 0; step < max_new; ++step) {
            if (static_cast<int>(ctx.size()) > T_) {
                ctx.erase(ctx.begin(), ctx.end() - T_);
            }
            auto cache = forward(ctx);
            auto logits = cache.logits.back();
            float temp = std::max(temperature, 0.05f);
            for (float& l : logits) l /= temp;

            std::vector<int> idx(V_);
            std::iota(idx.begin(), idx.end(), 0);
            int k = std::clamp(top_k, 1, V_);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });

            std::vector<float> top_l(k);
            for (int i = 0; i < k; ++i) top_l[i] = logits[idx[i]];
            auto probs = softmax(top_l);
            std::discrete_distribution<int> dist(probs.begin(), probs.end());
            int next_id = idx[dist(rng_)];

            ctx.push_back(next_id);
            char next_ch = vocab.id_to_char[next_id];
            if (next_ch == '\n') break;
            out.push_back(next_ch);
        }
        return out;
    }

private:
    static std::vector<float> softmax(const std::vector<float>& x) {
        float m = *std::max_element(x.begin(), x.end());
        std::vector<float> p(x.size());
        float s = 0.0f;
        for (size_t i = 0; i < x.size(); ++i) {
            p[i] = std::exp(x[i] - m);
            s += p[i];
        }
        for (float& v : p) v /= s;
        return p;
    }

    static float gelu(float x) {
        constexpr float k = 0.7978845608f;
        return 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
    }

    static float gelu_grad(float x) {
        constexpr float k = 0.7978845608f;
        float u = k * (x + 0.044715f * x * x * x);
        float th = std::tanh(u);
        float du = k * (1.0f + 3.0f * 0.044715f * x * x);
        return 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * du;
    }

    void layernorm_forward(const std::vector<std::vector<float>>& x,
                           const std::vector<float>& g,
                           const std::vector<float>& b,
                           std::vector<std::vector<float>>& out,
                           std::vector<float>& inv_std) const {
        int L = static_cast<int>(x.size());
        out.assign(L, std::vector<float>(D_, 0.0f));
        inv_std.assign(L, 1.0f);
        for (int t = 0; t < L; ++t) {
            float mean = 0.0f;
            for (float v : x[t]) mean += v;
            mean /= static_cast<float>(D_);
            float var = 0.0f;
            for (float v : x[t]) {
                float d = v - mean;
                var += d * d;
            }
            var /= static_cast<float>(D_);
            float is = 1.0f / std::sqrt(var + 1e-5f);
            inv_std[t] = is;
            for (int d = 0; d < D_; ++d) out[t][d] = ((x[t][d] - mean) * is) * g[d] + b[d];
        }
    }

    std::vector<std::vector<float>> layernorm_backward(
        const std::vector<std::vector<float>>& dout,
        const std::vector<std::vector<float>>& x,
        Tensor& g,
        Tensor& b,
        const std::vector<float>& inv_std) const {
        int L = static_cast<int>(x.size());
        std::vector<std::vector<float>> dx(L, std::vector<float>(D_, 0.0f));
        for (int t = 0; t < L; ++t) {
            float mean = 0.0f;
            for (float v : x[t]) mean += v;
            mean /= static_cast<float>(D_);
            float is = inv_std[t];
            std::vector<float> xhat(D_);
            float s1 = 0.0f, s2 = 0.0f;
            for (int d = 0; d < D_; ++d) {
                xhat[d] = (x[t][d] - mean) * is;
                g.grad[d] += dout[t][d] * xhat[d];
                b.grad[d] += dout[t][d];
                float dxh = dout[t][d] * g.data[d];
                s1 += dxh;
                s2 += dxh * xhat[d];
            }
            float invD = 1.0f / static_cast<float>(D_);
            for (int d = 0; d < D_; ++d) {
                float dxh = dout[t][d] * g.data[d];
                dx[t][d] = is * (dxh - invD * s1 - invD * xhat[d] * s2);
            }
        }
        return dx;
    }

    int V_, D_, H_, HD_, T_, FF_;
    std::mt19937 rng_;
    Tensor tok_emb_, pos_emb_, ln1_g_, ln1_b_, wq_, wk_, wv_, wo_;
    Tensor ln2_g_, ln2_b_, w1_, b1_, w2_, b2_, lnf_g_, lnf_b_, lm_head_;
};

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (static_cast<unsigned char>(c) >= 0x20) out.push_back(c);
    }
    return out;
}

std::string normalize_corpus(const std::string& raw) {
    std::string out;
    for (unsigned char uc : raw) {
        if (uc == '\n' || uc == '\r') {
            if (!out.empty() && out.back() != '\n') out.push_back('\n');
        } else if (uc >= 32 && uc <= 126) {
            out.push_back(static_cast<char>(std::tolower(uc)));
        }
    }
    if (out.size() > 700) out.resize(700);
    if (out.size() < 40) {
        out =
            "orbital mechanics predicts satellite paths around earth\n"
            "quantum circuits manipulate entangled qubits with gates\n"
            "compiler pipelines transform source code into machine bytes\n"
            "cryptographic hashes verify packet integrity across networks\n"
            "distributed consensus keeps cluster replicas synchronized\n";
    }
    return out;
}

int main(int argc, char** argv) {
    std::string corpus_path = "data/corpus.txt";
    std::string prompt = "orbital ";
    float temperature = 0.45f;
    int top_k = 4;
    int max_new = 56;
    int epochs = 110;
    bool json_mode = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--corpus" && i + 1 < argc) corpus_path = argv[++i];
        else if (arg == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (arg == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
        else if (arg == "--topk" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (arg == "--max-new" && i + 1 < argc) max_new = std::stoi(argv[++i]);
        else if (arg == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (arg == "--json") json_mode = true;
    }

    std::ifstream in(corpus_path);
    std::ostringstream ss;
    if (in) ss << in.rdbuf();
    std::string corpus = normalize_corpus(ss.str());
    Vocab vocab(corpus);

    constexpr int kCtx = 24;
    constexpr int kDim = 24;
    constexpr int kHeads = 3;
    PinkTransformer model(vocab.size(), kDim, kHeads, kCtx, 42);
    AdamW opt(0.018f);

    std::vector<int> tokens;
    for (char c : corpus) tokens.push_back(vocab.char_to_id.at(c));

    auto params = model.parameters();
    float first_loss = 0.0f;
    float final_loss = 0.0f;
    size_t stride = std::max<size_t>(6, tokens.size() / 42);

    for (int ep = 1; ep <= epochs; ++ep) {
        model.zero_grad();
        float loss_sum = 0.0f;
        int batches = 0;
        for (size_t i = 0; i + kCtx + 1 <= tokens.size(); i += stride) {
            std::vector<int> inp(tokens.begin() + i, tokens.begin() + i + kCtx);
            std::vector<int> tgt(tokens.begin() + i + 1, tokens.begin() + i + kCtx + 1);
            auto cache = model.forward(inp);
            loss_sum += model.backward(cache, tgt);
            ++batches;
        }
        opt.step(params);
        float avg = loss_sum / std::max(1, batches);
        if (ep == 1) first_loss = avg;
        final_loss = avg;
    }

    auto top_next = model.predict_next(vocab, prompt, temperature, 5);
    std::string completion = model.generate(vocab, prompt, max_new, temperature, top_k);
    float surprisal = model.sequence_surprisal(vocab, prompt);
    float perplexity = std::exp(std::min(surprisal, 12.0f));

    if (json_mode) {
        std::cout << std::fixed << std::setprecision(4)
                  << "{"
                  << "\"first_loss\":" << first_loss << ","
                  << "\"final_loss\":" << final_loss << ","
                  << "\"vocab_size\":" << vocab.size() << ","
                  << "\"surprisal\":" << surprisal << ","
                  << "\"perplexity\":" << perplexity << ","
                  << "\"completion\":\"" << json_escape(completion) << "\","
                  << "\"top_next\":[";
        for (size_t i = 0; i < top_next.size(); ++i) {
            std::string label(1, top_next[i].ch);
            if (top_next[i].ch == ' ') label = "<space>";
            else if (top_next[i].ch == '\n') label = "<newline>";
            if (i > 0) std::cout << ",";
            std::cout << "{\"token\":\"" << json_escape(label)
                      << "\",\"prob\":" << top_next[i].prob << "}";
        }
        std::cout << "]}\n";
    } else {
        std::cout << std::fixed << std::setprecision(4)
                  << "Loss: " << first_loss << " -> " << final_loss
                  << " | Perplexity: " << perplexity << "\n"
                  << "Completion: " << completion << "\n"
                  << "Top next tokens:\n";
        for (const auto& item : top_next) {
            std::string label = (item.ch == ' ') ? "<space>"
                              : (item.ch == '\n') ? "<newline>"
                              : std::string(1, item.ch);
            std::cout << "  " << label << " : " << (item.prob * 100.0f) << "%\n";
        }
    }
    return 0;
}
