#include "graph_generator.h"
#include<iostream>
#include<random>
#include<list>
#include<algorithm>
#include<filesystem>
#include<fstream>
#include<discrete_math.h>
// Boost 1.88.0
#include<boost/graph/adjacency_list.hpp>
#include<boost/graph/isomorphism.hpp>

typedef boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS> Graph;

static std::mt19937 random_engine;
static bool engine_initialized = false;

// Initializes the mersenne twister engine with a non-deterministic random seed. Sets engine_initialized to true
void initialize_engine() {
    std::random_device rand_dev;
    random_engine.seed(rand_dev());
    engine_initialized = true;
}

// Consumes the given seeds to produce a more spread sequence of 32 bit seeds, which are then fed into the engine. Given a set of seeds, the resulting generated numbers are deterministic. Also sets engine_initialized to true
void set_engine_seed(std::vector<unsigned int> &seeds) {
    std::seed_seq seq(seeds.begin(), seeds.end());
    random_engine.seed(seq);
    engine_initialized = true;
}

// Generates a random connected graph of n_nodes nodes with n_edges edges, and returns it in edge_list. Edges are returned as std::pairs, where in each pair the lowest numbered node comes first. Requires the random engine to be initiliazed first
void generate_connected_graph(const unsigned int &n_nodes, const unsigned int &n_edges, Edge_list &edge_list) {
    if (n_edges < n_nodes - 1 || n_edges > (n_nodes * (n_nodes - 1)) / 2) {
        std::cout << n_edges << " are not enough or excessive edges for a connected graph with " << n_nodes << " nodes" << std::endl;
        return;
    }
    if (!engine_initialized) {
        std::cout << "Engine not initialized" << std::endl;
        return;
    }
    static std::uniform_int_distribution<unsigned int> random_dist(0, n_nodes-1);
    unsigned int current_node, neighbor_node;
    edge_list.clear();
    edge_list.reserve(n_edges);
    std::list<unsigned int> new_nodes, visited_nodes;
    std::list<unsigned int>::iterator node_pos;
    for (unsigned int n = 0; n < n_nodes; n++) {
        new_nodes.push_back(n);
    }
    // Move the starting node to the visited nodes
    current_node = random_dist(random_engine);
    node_pos = new_nodes.begin();
    std::advance(node_pos, current_node);
    visited_nodes.splice(visited_nodes.end(), new_nodes, node_pos);
    
    while (new_nodes.size()) {
        // Select one of the nodes randomly as the future position
        neighbor_node = random_dist(random_engine);
        
        node_pos = std::find(new_nodes.begin(), new_nodes.end(), neighbor_node);
        // If the node has not been visited (i.e. it's still new), add an edge connecting it to the last node and mark it as visited
        if (node_pos != new_nodes.end()) {
            // Adds the edge ordered with the lowest numbered node first
            edge_list.push_back({std::min(current_node, neighbor_node), std::max(current_node, neighbor_node)});
            visited_nodes.splice(visited_nodes.end(), new_nodes, node_pos);
        }
        // Move to this node
        current_node = neighbor_node;
    }
    
    std::pair<unsigned int, unsigned int> edge;
    // Add random edges until reaching the desired number of edges
    while (edge_list.size() < n_edges) {
        current_node = random_dist(random_engine);
        neighbor_node = random_dist(random_engine);
        edge = {std::min(current_node, neighbor_node), std::max(current_node, neighbor_node)};
        // If the edge is not already present, add it
        if (std::find(edge_list.begin(), edge_list.end(), edge) == edge_list.end()) {
            edge_list.push_back(edge);
        }
    }
}

// Generates a random connected graph of n_nodes nodes with a random number of edges, and returns it in edge_list. Edges are returned as std::pairs, where in each pair the lowest numbered node comes first. Requires the random engine to be initiliazed first, but its output for a given seed is deterministic
void generate_random_edge_connected_graph(const unsigned int &n_nodes, Edge_list &edge_list) {
    std::uniform_int_distribution<unsigned int> random_dist(n_nodes - 1, (n_nodes * (n_nodes - 1)) / 2);
    generate_connected_graph(n_nodes, random_dist(random_engine), edge_list);
}

// Generates a set of n_graphs graphs with n_nodes nodes with a random number of edges in graphs, so that no graph is repeated. The edge list has pairs ordered so that the lowest numbered node comes first. Requires the random engine to be initialized first
void generate_random_edge_connected_graph_set(const unsigned int &n_nodes, const unsigned int &n_graphs, std::vector<Edge_list> &graphs) {
    if (!engine_initialized) {
        std::cout << "Engine not initialized" << std::endl;
        return;
    }
    std::uniform_int_distribution<unsigned int> random_dist(n_nodes - 1, (n_nodes * (n_nodes - 1)) / 2);
    graphs.resize(n_graphs);
    unsigned int count = 0;
    while (count < n_graphs) {
        generate_connected_graph(n_nodes, random_dist(random_engine), graphs[count]);
        Graph new_graph(graphs[count].begin(), graphs[count].end(), n_nodes);
        // If the new graph is isomorphic to an existing graph, generate a new graph
        for (int j = 0; j < count; j++) {
            Graph old_graph(graphs[j].begin(), graphs[j].end(), n_nodes);
            if (boost::isomorphism(new_graph, old_graph)) {
                continue;
            }
        }
        // If the graph is not isomorphic to any existing graph, keep it
        count++;
    }
}

// Number of non-isomorphic graphs with 0, 1, ..., 12 nodes (https://oeis.org/A000088)
static constexpr unsigned long long GENERAL_GRAPH_COUNTS[] = {1, 1, 2, 4, 11, 34, 156, 1044, 12346, 274668, 12005168, 1018997864, 165091172592};
// Number of non-isomorphic connected graphs with 0, 1, ..., 12 nodes (https://oeis.org/A001349)
static constexpr unsigned long long CONNECTED_GRAPH_COUNTS[] = {1, 1, 1, 2, 6, 21, 112, 853, 11117, 261080, 11716571, 1006700565, 164059830476};
static constexpr unsigned int MAX_LIST_NODES = 12;

// Returns the approximate size in bytes of the list of all graphs with n_nodes nodes
static double estimate_list_size(unsigned int const &n_nodes, bool const &connected) {
    const double n_graphs = connected ? CONNECTED_GRAPH_COUNTS[n_nodes] : GENERAL_GRAPH_COUNTS[n_nodes];
    // Most graphs have around half of the edges, with at least 5 characters each, besides the graph number
    return n_graphs * (5.0 * n_nodes * (n_nodes - 1) / 4 + std::to_string(static_cast<unsigned long long>(n_graphs)).size() + 2);
}

// Returns the path of the list of all graphs with n_nodes nodes, where for_all_graphs looks for it
static std::filesystem::path graph_list_path(unsigned int const &n_nodes, bool const &connected) {
    return std::filesystem::current_path() / "data" / "graphs" / (connected ? "connected" : "general") / (std::to_string(n_nodes) + ".txt");
}

// Parses a graph from a line in graph6 format, which is the output format of nauty (described in lib/nauty/formats.txt). The edges have the lowest numbered node first, start at 0 and are in lexicographic order. Returns false if the line is not a valid graph6 graph with at most 62 nodes
bool parse_graph6(std::string const &line, unsigned int &n_nodes, Edge_list &edge_list) {
    edge_list.clear();
    const std::size_t length = line.find_last_not_of("\r\n") + 1; // 0 if there is nothing else
    if (length == 0 || line[0] < 63 || line[0] > 63 + 62) {
        return false;
    }
    n_nodes = line[0] - 63;
    const std::size_t n_bits = n_nodes * (n_nodes - 1) / 2;
    if (length != 1 + (n_bits + 5) / 6) {
        return false;
    }
    for (std::size_t j = 1; j < length; j++) {
        if (line[j] < 63 || line[j] > 126) {
            return false;
        }
    }
    // The bits are the upper triangle of the adjacency matrix by columns (0,1), (0,2), (1,2), (0,3), ..., in groups of 6 bits starting from the highest one, with 63 added to each group
    for (unsigned int a = 0; a < n_nodes; a++) {
        for (unsigned int b = a + 1; b < n_nodes; b++) {
            const std::size_t bit = b * (b - 1) / 2 + a;
            if (((line[1 + bit / 6] - 63) >> (5 - bit % 6)) & 1) {
                edge_list.push_back({a, b});
            }
        }
    }
    return true;
}

// Returns a graph in the edge list format of the files in data/graphs/, "graph_num: a,b; c,d; ...", with nodes starting at 1. It can be read with simple_graph::parse_graph_from_line
std::string edge_list_to_line(unsigned long long const &graph_num, Edge_list const &edge_list) {
    std::string line = std::to_string(graph_num) + ":";
    for (std::size_t j = 0; j < edge_list.size(); j++) {
        line += (j == 0) ? " " : "; ";
        line += std::to_string(edge_list[j].first + 1) + "," + std::to_string(edge_list[j].second + 1);
    }
    return line;
}

// Translates all the graphs of n_nodes nodes in graph6_input, with one graph6 graph per line, to the edge list format of the files in data/graphs/ and writes them in output, numbered from 1. Returns the number of graphs, or -1 if a graph is not valid or could not be written
long long translate_graph6(std::FILE* graph6_input, unsigned int const &n_nodes, std::ostream &output) {
    char buffer[512]; // The longest supported graph has 1 + 316 characters, for 62 nodes
    long long n_graphs = 0;
    unsigned int parsed_nodes = 0;
    Edge_list edge_list;
    while (std::fgets(buffer, sizeof(buffer), graph6_input)) {
        if (!parse_graph6(buffer, parsed_nodes, edge_list) || parsed_nodes != n_nodes) {
            return -1;
        }
        n_graphs++;
        output << edge_list_to_line(n_graphs, edge_list) << '\n';
        if (!output) {
            return -1;
        }
    }
    return n_graphs;
}

// Generates all non-isomorphic graphs with n_nodes nodes using geng from nauty, restricted to connected graphs if connected is true, and saves them in data/graphs/connected/ or data/graphs/general/, to be read with for_all_graphs. If the file already exists it is kept, unless overwrite is true. Returns true if the file is available at the end.
// Requires geng to be compiled, by running "./configure" and "make geng" in lib/nauty. The graphs have the same order and labels as the lists from http://combos.org/nauty
bool generate_all_graphs(unsigned int const &n_nodes, bool const &connected, bool const &overwrite) {
    if (n_nodes < 1 || n_nodes > MAX_LIST_NODES) {
        std::cout << "The number of nodes must be between 1 and " << MAX_LIST_NODES << ", there are too many graphs to list otherwise" << std::endl;
        return false;
    }
    const std::filesystem::path list_path = graph_list_path(n_nodes, connected);
    if (std::filesystem::exists(list_path) && !overwrite) {
        std::cout << list_path << " already exists, keeping it" << std::endl;
        return true;
    }

    // Relative to StabilizerStates, as the data folder
    std::filesystem::path geng_path = std::filesystem::path("..") / "lib" / "nauty" / "geng";
    #ifdef _WIN32
        geng_path += ".exe";
    #endif
    if (!std::filesystem::exists(geng_path)) {
        std::cout << "Could not find " << geng_path << ". Run ./configure and make geng in lib/nauty to compile it" << std::endl;
        return false;
    }

    std::filesystem::create_directories(list_path.parent_path());
    const double list_size = estimate_list_size(n_nodes, connected);
    if (std::filesystem::space(list_path.parent_path()).available < 1.1 * list_size) {
        std::cout << "Not enough disk space, the list needs about " << list_size / 1e9 << " GB" << std::endl;
        return false;
    }

    // Write to a temporary file first, so that an interrupted run never leaves an incomplete list in its place
    std::filesystem::path temporary_path = list_path;
    temporary_path += ".tmp";
    std::ofstream list_file(temporary_path, std::ofstream::binary|std::ofstream::trunc);
    if (!list_file.is_open()) {
        std::cout << "Could not write to " << temporary_path << std::endl;
        return false;
    }
    const std::string command = geng_path.string() + (connected ? " -c" : "") + " -q " + std::to_string(n_nodes);
    std::FILE* geng_output = popen(command.c_str(), "r");
    if (geng_output == nullptr) {
        std::cout << "Could not run " << command << std::endl;
        list_file.close();
        std::filesystem::remove(temporary_path);
        return false;
    }
    const long long n_graphs = translate_graph6(geng_output, n_nodes, list_file);
    const int geng_status = pclose(geng_output);
    list_file.close();

    const unsigned long long expected_graphs = connected ? CONNECTED_GRAPH_COUNTS[n_nodes] : GENERAL_GRAPH_COUNTS[n_nodes];
    if (n_graphs < 0 || geng_status != 0 || !list_file || static_cast<unsigned long long>(n_graphs) != expected_graphs) {
        std::cout << "Could not generate the graphs, got " << n_graphs << " out of " << expected_graphs << " from " << command << std::endl;
        std::filesystem::remove(temporary_path);
        return false;
    }
    std::filesystem::rename(temporary_path, list_path);
    std::cout << "Saved " << n_graphs << " graphs in " << list_path << std::endl;
    return true;
}

// Prompts for the number of vertices and the type of graphs, and saves all of them with generate_all_graphs
void generate_graph_list() {
    unsigned int const n_nodes = ask_unsigned_int("Enter the number of vertices");
    bool const connected = ask_bool("Restrict to connected graphs?");
    bool overwrite = false;
    if (n_nodes >= 1 && n_nodes <= MAX_LIST_NODES) {
        if (std::filesystem::exists(graph_list_path(n_nodes, connected))) {
            overwrite = ask_bool("The list already exists. Replace it?");
            if (!overwrite) {
                return;
            }
        }
        const double list_size = estimate_list_size(n_nodes, connected);
        if (list_size > 1e9 && !ask_bool("The list will need about " + std::to_string(static_cast<long long>(list_size / 1e9 + 0.5)) + " GB. Continue?")) {
            return;
        }
    }
    generate_all_graphs(n_nodes, connected, overwrite);
}
