#include<iostream>
#include<fstream>
#include<complex>
#include<vector>
#include<algorithm>
#include<utility> // std::pair
#include<tuple>
#include<bitset> // Print numbers as binary easily
#include<filesystem> // Current directory
#include<chrono> // Timing
#include<Eigen/Dense>
#include<unsupported/Eigen/CXX11/Tensor>
#include<sstream>
#include<memory>
#include<omp.h>
#include<displaced_Qfunc.h>
#include<sym_space.h>
#include<Qfunc.h>
#include<GF2N.h>
#include<discrete_math.h>
#include "graph.h"
#include "graph_state.h"
#include "graph_generator.h"

// Returns the expected value of Sx^r for a graph state given by its adjacency matrix Adj
int exp_val_Sx_r(const unsigned int &n_qubits, const unsigned int &r, GF2N_matrix const &adj) {
    int exp_val = 0;
    unsigned int adj_sums = 0, eta = 0, pairs = 0;
    nested_basis_loop(n_qubits, r, 
    [&] (unsigned int const* const j_vector) {
        adj_sums = eta = pairs = 0;
        for (int l = 0; l < r; l++) {
            adj_sums ^= adj[j_vector[l] - 1]; // Sum of the j_vector rows of Adj (j starts at 1, but the first element in Adj is 0)
            eta ^= 1 << (j_vector[l] - 1); // Sum of the j_vector basis vectors (j starts at 1, but the first basis vector should be 0x1)
        }
        if (adj_sums == 0) {
            pairs = 0;
            for (int m = 1; m < n_qubits; m++) { // Vertex 0 can be skipped: adj_sums == 0 means that it has an even number of neighbors in eta
                for (int k = 1; k <= m; k++) {
                    pairs += get_bit(adj[m], k) * get_bit(eta, m) * get_bit(eta, k);
                }
            }
            exp_val += 1 - 2 * (pairs % 2);
        }
    }
    );
    return exp_val;
}

// Calculates the exact expected values of Sx^r for r = 1, ..., 4 for all graph states with a prompted number of qubits and saves them in the same order as the database
void classify_graphs() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    bool connected = ask_bool("Restrict to connected graphs?");
    const std::filesystem::path cwd = std::filesystem::current_path();
    std::ofstream save_file(cwd.string()+"/data/graphs/Sx_exp_q"+std::to_string(n_qubits)+".txt",std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);

    if (save_file.is_open()) {
        for_all_graphs(n_qubits, connected,
        [&] (simple_graph const &graph, const unsigned int &graph_num) {
            for (int j = 1; j <= 4; j++) {
                save_file << exp_val_Sx_r(n_qubits, j, graph.get_adj()) << ", ";
            }
            save_file << "\n";
            std::cout << graph_num << "\n";
        }
        );
    } else {
        std::cout << "Could not save expected values" << std::endl;
    }
}

void save_gmnk() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;
    std::vector<kravchuk_exp> gmnk = get_all_gmnk(n_qubits);
    int num = 0;
    std::string prefix = "gmnk/q" + std::to_string(n_qubits) + "_";
    sym_space_loop(n_qubits, [&] (int const &r, int const &q, int const &p) {
        save_symQfunc(gmnk[p + (q + r * (n_qubits + 1)) * (n_qubits + 1)].as_binom_tensor(), prefix + std::to_string(num) + ".txt");
        num++;
    });
}

void compare_graph_localization() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;
    bool connected = ask_bool("Restrict to connected graphs?");
    Eigen::Tensor<double, 0> loc;
    Eigen::Tensor<int, 0> loc2;
    
    const std::filesystem::path cwd = std::filesystem::current_path();
    std::ofstream save_file(cwd.string()+"/data/graphs/loc_q"+std::to_string(n_qubits)+".txt",std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    if (save_file.is_open()) {
        auto start = std::chrono::high_resolution_clock::now();
        for_all_graph_states(n_qubits, connected, [&] (graph_state &state, unsigned int const &graph_num) {
            Eigen::Tensor<double, 3> const& symQ = state.get_symQ();
            loc = symQ.square().sum();
            save_file << loc(0) << ", ";
            Eigen::Tensor<int, 3> const& C_A = state.get_characteristic();
            loc2 = C_A.square().sum();
            save_file << loc2(0) << "\n";
            std::cout << graph_num << "\n";
        });
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float> duration = end - start;
        std::cout << "Calculating took " << duration.count() << "s" << std::endl;
    } else {
        std::cout << "Could not save localization values" << std::endl;
    }
}

void save_coherent_state_symQ() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;
    unsigned int const type = ask_unsigned_int("Select coherent state type: 0 for SU(2) coherent, 1 for discrete coherent");
    Eigen::Tensor<double, 3> characteristic, symQ;
    std::string filename;
    double n_x, n_y, n_z, norm;
    unsigned int s, t, u;
    switch(type) {
        case 0:
        std::cout << "Enter a Bloch vector (possibly non-normalized)" << std::endl;
        n_x = parse_double();
        n_y = parse_double();
        n_z = parse_double();
        norm = std::sqrt(n_x * n_x + n_y * n_y + n_z * n_z);
        n_x /= norm;
        n_y /= norm;
        n_z /= norm;
        characteristic = get_Rmnk(n_qubits);
        sym_space_loop(n_qubits, [&] (int const &r, int const &q, int const &p) {
            characteristic(p, q, r) *= std::pow(n_x, (-p + q + r) / 2) * std::pow(n_y, (p + q - r) / 2) * std::pow(n_z, (p - q + r) / 2);
        });
        symQ = characteristic_symQ(n_qubits, qubitstate_size, characteristic);
        std::cout << "Enter a filename, without number of qubits and filetype" << std::endl;
        std::cin >> filename;
        save_symQfunc(symQ, filename + "_q" + std::to_string(n_qubits) + ".txt");
        return;
        case 1:
        std::cout << "Enter valid weights of the coherent state" << std::endl;
        s = parse_unsigned_int();
        t = parse_unsigned_int();
        u = parse_unsigned_int();
        // <xi|D^dagger Z^gamma X^eta D|xi> has a factor of 3^(-(p+q+r)/4), besides the sign added up in gmnk
        characteristic = get_gmnk(n_qubits, s, t, u);
        sym_space_loop(n_qubits, [&] (int const &r, int const &q, int const &p) {
            characteristic(p, q, r) *= std::pow(SQRT3, -(p + q + r) / 2);
        });
        symQ = characteristic_symQ(n_qubits, qubitstate_size, characteristic);
        filename = "coherent_" + std::to_string(s) + "_" + std::to_string(t) + "_" + std::to_string(u) + "_q" + std::to_string(n_qubits) + ".txt";
        save_symQfunc(symQ, filename);
        return;
        default:
        std::cout << "Non valid coherent type" << std::endl;
        return;
    }
}

void max_displaced_disconnected_graphs_distances() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;

    const std::filesystem::path cwd = std::filesystem::current_path();
    std::string save_folder = cwd.string()+"/data/disp_dist/complete/";
    std::string max_G_distances_filename = "max_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_R_distances_filename = "max_R_q" + std::to_string(n_qubits) + ".txt";
    std::string max_disp_G_filename = "max_disp_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_disp_R_filename = "max_disp_R_q" + std::to_string(n_qubits) + ".txt";
    std::ofstream max_G_distances_file(save_folder + max_G_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_R_distances_file(save_folder + max_R_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_disp_G_file(save_folder + max_disp_G_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_disp_R_file(save_folder + max_disp_R_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);

    double max_G_distance, max_R_distance;
    std::tuple<unsigned int, unsigned int> max_G_parameters, max_R_parameters;


    if (max_G_distances_file.is_open() && max_R_distances_file.is_open() && max_disp_G_file.is_open() && max_disp_R_file.is_open()) {
        for_all_graph_states(
            n_qubits, false, 
            [&](graph_state &state, const unsigned int &graph_num) {
                max_displaced_distances(n_qubits, qubitstate_size, state.get_Qfunc(), state.get_symQ(), max_G_distance, max_R_distance, max_G_parameters, max_R_parameters);
                max_G_distances_file << max_G_distance << "\n";
                max_R_distances_file << max_R_distance << "\n";
                max_disp_G_file << std::get<0>(max_G_parameters) << ", " << std::get<1>(max_G_parameters) << "\n";
                max_disp_R_file << std::get<0>(max_R_parameters) << ", " << std::get<1>(max_R_parameters) << "\n";
                std::cout << graph_num << "\n";
            }
        );
        max_G_distances_file.close();
        max_R_distances_file.close();
        max_disp_G_file.close();
        max_disp_R_file.close();

    } else {
        std::cout << "Could not save minmax results" << std::endl;
    }
}

void max_clifford_disconnected_graphs_distances() {
    unsigned int const n_qubits = ask_unsigned_int("Enter the number of qubits");
    unsigned int const qubitstate_size = 1 << n_qubits;

    const std::filesystem::path cwd = std::filesystem::current_path();
    std::string save_folder = cwd.string()+"/data/clif_dist/complete/";
    std::string max_G_distances_filename = "max_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_R_distances_filename = "max_R_q" + std::to_string(n_qubits) + ".txt";
    std::string max_cliff_G_filename = "max_cliff_G_q" + std::to_string(n_qubits) + ".txt";
    std::string max_cliff_R_filename = "max_cliff_R_q" + std::to_string(n_qubits) + ".txt";
    std::ofstream max_G_distances_file(save_folder + max_G_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_R_distances_file(save_folder + max_R_distances_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_cliff_G_file(save_folder + max_cliff_G_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);
    std::ofstream max_cliff_R_file(save_folder + max_cliff_R_filename,std::ofstream::out|std::ofstream::ate|std::ofstream::trunc);

    double max_G_distance, max_R_distance;
    std::tuple<unsigned int, unsigned int, unsigned int> max_G_parameters, max_R_parameters;


    if (max_G_distances_file.is_open() && max_R_distances_file.is_open() && max_cliff_G_file.is_open() && max_cliff_R_file.is_open()) {
        for_all_graph_states(
            n_qubits, false, 
            [&](graph_state &state, const unsigned int &graph_num) {
                max_lClifford_distances(n_qubits, qubitstate_size, state.get_operational_state(), max_G_distance, max_R_distance, max_G_parameters, max_R_parameters);
                max_G_distances_file << max_G_distance << "\n";
                max_R_distances_file << max_R_distance << "\n";
                max_cliff_G_file << std::get<0>(max_G_parameters) << ", " << std::get<1>(max_G_parameters) << ", " << std::get<2>(max_G_parameters) << "\n";
                max_cliff_R_file << std::get<0>(max_R_parameters) << ", " << std::get<1>(max_R_parameters) << ", " << std::get<2>(max_R_parameters) << "\n";
                std::cout << graph_num << "\n";
            }
        );
        max_G_distances_file.close();
        max_R_distances_file.close();
        max_cliff_G_file.close();
        max_cliff_R_file.close();

    } else {
        std::cout << "Could not save minmax results" << std::endl;
    }
}

int main() {
    max_clifford_disconnected_graphs_distances();

    return 0;
}