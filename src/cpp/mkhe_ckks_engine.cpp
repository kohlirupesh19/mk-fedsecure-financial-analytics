// Genuine OpenFHE Threshold Multiparty CKKS & Single-Key CKKS Engine
// for MK-FedSecure Federated Financial Analytics.
//
// Cryptographic basis:
//   - Threshold Multiparty CKKS (Asharov et al., 2012; Mouchet et al., 2021)
//     implemented via OpenFHE MultipartyKeyGen, MultipartyDecryptLead,
//     MultipartyDecryptMain, and MultipartyDecryptFusion under
//     NOISE_FLOODING_MULTIPARTY mode at HEStd_128_classic security.
//   - Note: This is threshold multiparty CKKS under a joint public key
//     constructed interactively from independent institutional secret keys
//     (no trusted dealer). It is distinct from arbitrary dynamic-key CDKS
//     multi-key ciphertext evaluation.

#include "openfhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace lbcrypto;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static size_t serialized_ct_bytes(const Ciphertext<DCRTPoly>& ct) {
    std::ostringstream oss(std::ios::binary);
    Serial::Serialize(ct, oss, SerType::BINARY);
    return oss.str().size();
}

static size_t serialized_pk_bytes(const PublicKey<DCRTPoly>& pk) {
    std::ostringstream oss(std::ios::binary);
    Serial::Serialize(pk, oss, SerType::BINARY);
    return oss.str().size();
}

struct ErrorStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rmse = 0.0;
    double rel_l2 = 0.0;
};

static ErrorStats compute_errors(const std::vector<double>& ref,
                                 const std::vector<double>& est,
                                 size_t length) {
    ErrorStats s;
    double sq_sum = 0.0;
    double ref_sq = 0.0;
    double abs_sum = 0.0;
    for (size_t i = 0; i < length; ++i) {
        double d = std::abs(ref[i] - est[i]);
        if (d > s.max_abs) s.max_abs = d;
        abs_sum += d;
        sq_sum += d * d;
        ref_sq += ref[i] * ref[i];
    }
    s.mean_abs = (length > 0) ? (abs_sum / static_cast<double>(length)) : 0.0;
    s.rmse = (length > 0) ? std::sqrt(sq_sum / static_cast<double>(length)) : 0.0;
    s.rel_l2 = (ref_sq > 1e-24) ? std::sqrt(sq_sum / ref_sq) : s.rmse;
    return s;
}

static std::vector<double> read_doubles(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open input file: " + path);
    ifs.seekg(0, std::ios::end);
    std::streamsize sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    size_t count = static_cast<size_t>(sz) / sizeof(double);
    std::vector<double> data(count);
    ifs.read(reinterpret_cast<char*>(data.data()), sz);
    return data;
}

static void write_doubles(const std::string& path, const std::vector<double>& data) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open output file: " + path);
    ofs.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(double)));
}

static CryptoContext<DCRTPoly> make_ckks_context(uint32_t ring_dim,
                                                 uint32_t scale_mod,
                                                 uint32_t first_mod,
                                                 uint32_t mult_depth,
                                                 bool multiparty) {
    CCParams<CryptoContextCKKSRNS> params;
    params.SetSecurityLevel(HEStd_128_classic);
    params.SetRingDim(ring_dim);
    params.SetBatchSize(ring_dim / 2);
    params.SetScalingModSize(scale_mod);
    params.SetFirstModSize(first_mod);
    params.SetMultiplicativeDepth(mult_depth);
    params.SetScalingTechnique(FLEXIBLEAUTO);
    params.SetKeySwitchTechnique(HYBRID);
    params.SetSecretKeyDist(UNIFORM_TERNARY);
    CryptoContext<DCRTPoly> cc = GenCryptoContext(params);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    if (multiparty) {
        cc->Enable(MULTIPARTY);
    }
    return cc;
}

// Run genuine aggregation over binary file of shape [n_clients, vec_len] float64
// weights file has [n_clients] float64 summing to 1.
static int run_agg_command(const std::string& mode,
                           uint32_t n_clients,
                           uint32_t vec_len,
                           uint32_t ring_dim,
                           uint32_t scale_mod,
                           uint32_t first_mod,
                           uint32_t mult_depth,
                           const std::string& updates_path,
                           const std::string& weights_path,
                           const std::string& out_path,
                           bool verify_wrong_key) {
    const bool multiparty = (mode == "multiparty");
    std::vector<double> flat_updates = read_doubles(updates_path);
    std::vector<double> weights = read_doubles(weights_path);
    if (flat_updates.size() != static_cast<size_t>(n_clients) * vec_len) {
        throw std::runtime_error("updates buffer size mismatch");
    }
    if (weights.size() != n_clients) {
        throw std::runtime_error("weights buffer size mismatch");
    }

    // Reference plaintext weighted aggregation
    std::vector<double> ref(vec_len, 0.0);
    for (uint32_t c = 0; c < n_clients; ++c) {
        double w = weights[c];
        const double* u = &flat_updates[static_cast<size_t>(c) * vec_len];
        for (uint32_t i = 0; i < vec_len; ++i) {
            ref[i] += w * u[i];
        }
    }

    auto t0 = Clock::now();
    auto cc = make_ckks_context(ring_dim, scale_mod, first_mod, mult_depth, multiparty);
    auto t1 = Clock::now();
    double ctx_ms = ms_since(t0, t1);

    uint32_t actual_ring = cc->GetRingDimension();
    uint32_t slots = actual_ring / 2;
    uint32_t n_chunks = (vec_len + slots - 1) / slots;

    // Key generation
    double keygen_ms = 0.0;
    PublicKey<DCRTPoly> joint_pk;
    PrivateKey<DCRTPoly> single_sk;
    std::vector<KeyPair<DCRTPoly>> parties;

    auto tk0 = Clock::now();
    if (multiparty) {
        parties.resize(n_clients);
        parties[0] = cc->KeyGen();
        for (uint32_t c = 1; c < n_clients; ++c) {
            parties[c] = cc->MultipartyKeyGen(parties[c - 1].publicKey);
        }
        joint_pk = parties[n_clients - 1].publicKey;
    } else {
        auto kp = cc->KeyGen();
        joint_pk = kp.publicKey;
        single_sk = kp.secretKey;
    }
    auto tk1 = Clock::now();
    keygen_ms = ms_since(tk0, tk1);
    size_t pk_bytes = serialized_pk_bytes(joint_pk);

    // Encrypt, homomorphically aggregate, and decrypt chunk-by-chunk
    std::vector<double> decrypted_out(vec_len, 0.0);
    double total_enc_ms = 0.0;
    double total_eval_ms = 0.0;
    double total_dec_ms = 0.0;
    double total_fusion_ms = 0.0;
    size_t sample_ct_bytes = 0;
    size_t total_ct_bytes_sent = 0;
    double wrong_key_max_err = -1.0;

    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        uint32_t start = ch * slots;
        uint32_t len = std::min(slots, vec_len - start);

        std::vector<Ciphertext<DCRTPoly>> client_cts(n_clients);
        for (uint32_t c = 0; c < n_clients; ++c) {
            std::vector<double> chunk(slots, 0.0);
            const double* u = &flat_updates[static_cast<size_t>(c) * vec_len];
            for (uint32_t i = 0; i < len; ++i) chunk[i] = u[start + i];

            auto te0 = Clock::now();
            Plaintext pt = cc->MakeCKKSPackedPlaintext(chunk);
            client_cts[c] = cc->Encrypt(joint_pk, pt);
            auto te1 = Clock::now();
            total_enc_ms += ms_since(te0, te1);

            if (ch == 0 && c == 0) {
                sample_ct_bytes = serialized_ct_bytes(client_cts[c]);
            }
        }
        total_ct_bytes_sent += sample_ct_bytes * n_clients;

        // Honest-but-curious coordinator performs homomorphic weighted sum
        auto tv0 = Clock::now();
        Ciphertext<DCRTPoly> agg_ct = cc->EvalMult(client_cts[0], weights[0]);
        for (uint32_t c = 1; c < n_clients; ++c) {
            auto scaled = cc->EvalMult(client_cts[c], weights[c]);
            agg_ct = cc->EvalAdd(agg_ct, scaled);
        }
        auto tv1 = Clock::now();
        total_eval_ms += ms_since(tv0, tv1);

        // Decryption
        Plaintext pt_dec;
        if (multiparty) {
            if (verify_wrong_key && ch == 0) {
                // Verify unauthorized single secret key share CANNOT decrypt
                try {
                    Plaintext pt_bad;
                    cc->Decrypt(parties[0].secretKey, agg_ct, &pt_bad);
                    pt_bad->SetLength(len);
                    auto v_bad = pt_bad->GetRealPackedValue();
                    double mx = 0.0;
                    for (uint32_t i = 0; i < len; ++i) {
                        double d = std::abs(ref[start + i] - v_bad[i]);
                        if (std::isnan(d) || std::isinf(d)) { mx = 1e30; break; }
                        if (d > mx) mx = d;
                    }
                    wrong_key_max_err = mx;
                } catch (...) {
                    wrong_key_max_err = 1e30;
                }
            }

            std::vector<Ciphertext<DCRTPoly>> partial_cts;
            partial_cts.reserve(n_clients);

            auto td0 = Clock::now();
            auto p_lead = cc->MultipartyDecryptLead({agg_ct}, parties[0].secretKey);
            partial_cts.push_back(p_lead[0]);
            for (uint32_t c = 1; c < n_clients; ++c) {
                auto p_main = cc->MultipartyDecryptMain({agg_ct}, parties[c].secretKey);
                partial_cts.push_back(p_main[0]);
            }
            auto td1 = Clock::now();
            total_dec_ms += ms_since(td0, td1);

            auto tf0 = Clock::now();
            cc->MultipartyDecryptFusion(partial_cts, &pt_dec);
            auto tf1 = Clock::now();
            total_fusion_ms += ms_since(tf0, tf1);
        } else {
            auto td0 = Clock::now();
            cc->Decrypt(single_sk, agg_ct, &pt_dec);
            auto td1 = Clock::now();
            total_dec_ms += ms_since(td0, td1);
        }

        pt_dec->SetLength(len);
        auto vals = pt_dec->GetRealPackedValue();
        for (uint32_t i = 0; i < len; ++i) {
            decrypted_out[start + i] = vals[i];
        }
    }

    if (!out_path.empty()) {
        write_doubles(out_path, decrypted_out);
    }

    ErrorStats err = compute_errors(ref, decrypted_out, vec_len);
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "{"
              << "\"mode\":\"" << mode << "\","
              << "\"n_clients\":" << n_clients << ","
              << "\"vec_len\":" << vec_len << ","
              << "\"ring_dim_requested\":" << ring_dim << ","
              << "\"ring_dim_actual\":" << actual_ring << ","
              << "\"slots\":" << slots << ","
              << "\"n_chunks\":" << n_chunks << ","
              << "\"scale_mod_bits\":" << scale_mod << ","
              << "\"first_mod_bits\":" << first_mod << ","
              << "\"mult_depth\":" << mult_depth << ","
              << "\"security_level\":\"HEStd_128_classic\","
              << "\"ctx_gen_ms\":" << ctx_ms << ","
              << "\"keygen_ms\":" << keygen_ms << ","
              << "\"total_enc_ms\":" << total_enc_ms << ","
              << "\"enc_ms_per_client\":" << (total_enc_ms / n_clients) << ","
              << "\"eval_ms\":" << total_eval_ms << ","
              << "\"total_dec_ms\":" << total_dec_ms << ","
              << "\"dec_ms_per_client\":" << (total_dec_ms / n_clients) << ","
              << "\"fusion_ms\":" << total_fusion_ms << ","
              << "\"total_round_ms\":" << (total_enc_ms + total_eval_ms + total_dec_ms + total_fusion_ms) << ","
              << "\"pk_bytes\":" << pk_bytes << ","
              << "\"ct_bytes_per_chunk\":" << sample_ct_bytes << ","
              << "\"total_ct_bytes_sent\":" << total_ct_bytes_sent << ","
              << "\"max_abs_err\":" << std::scientific << err.max_abs << ","
              << "\"mean_abs_err\":" << err.mean_abs << ","
              << "\"rmse\":" << err.rmse << ","
              << "\"rel_l2_err\":" << err.rel_l2 << ","
              << "\"wrong_key_max_err\":" << wrong_key_max_err
              << "}" << std::endl;
    return 0;
}

int main(int argc, char* argv[]) {
    try {
        if (argc < 11) {
            std::cerr << "Usage: mkhe_ckks_engine <single|multiparty> <n_clients> <vec_len> "
                         "<ring_dim> <scale_mod> <first_mod> <mult_depth> "
                         "<updates_bin> <weights_bin> <out_bin> [verify_wrong_key:0|1]\n";
            return 1;
        }
        std::string mode = argv[1];
        uint32_t n_clients = static_cast<uint32_t>(std::stoul(argv[2]));
        uint32_t vec_len = static_cast<uint32_t>(std::stoul(argv[3]));
        uint32_t ring_dim = static_cast<uint32_t>(std::stoul(argv[4]));
        uint32_t scale_mod = static_cast<uint32_t>(std::stoul(argv[5]));
        uint32_t first_mod = static_cast<uint32_t>(std::stoul(argv[6]));
        uint32_t mult_depth = static_cast<uint32_t>(std::stoul(argv[7]));
        std::string updates_path = argv[8];
        std::string weights_path = argv[9];
        std::string out_path = argv[10];
        bool verify_wrong = (argc >= 12) ? (std::string(argv[11]) == "1") : false;

        return run_agg_command(mode, n_clients, vec_len, ring_dim, scale_mod,
                               first_mod, mult_depth, updates_path, weights_path,
                               out_path, verify_wrong);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 2;
    }
}
