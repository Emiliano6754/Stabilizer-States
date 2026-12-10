#ifndef GRAPH_GENERATOR_H
#define GRAPH_GENERATOR_H

#include<vector>
#include<string>
#include<utility>
#include<cstdio> // std::FILE
#include<ostream>
#include "graph.h"

// Initializes the mersenne twister engine with a non-deterministic random seed. Sets engine_initialized to true
void initialize_engine();

// Consumes the given seeds to produce a more spread sequence of 32 bit seeds, which are then fed into the engine. Given a set of seeds, the resulting generated numbers are deterministic. Also sets engine_initialized to true
void set_engine_seed(std::vector<unsigned int> &seeds);

// Generates a random connected graph of n_nodes nodes with n_edges edges, and returns it in edge_list. Edges are returned as std::pairs, where in each pair the lowest numbered node comes first. Requires the random engine to be initiliazed first
void generate_connected_graph(const unsigned int &n_nodes, const unsigned int &n_edges, Edge_list &edge_list);

// Generates a random connected graph of n_nodes nodes with a random number of edges, and returns it in edge_list. Edges are returned as std::pairs, where in each pair the lowest numbered node comes first. Requires the random engine to be initiliazed first, but its output for a given seed is deterministic
void generate_random_edge_connected_graph(const unsigned int &n_nodes, Edge_list &edge_list);

// Generates a set of n_graphs graphs with n_nodes nodes with a random number of edges in graphs, so that no graph is repeated. The edge list has pairs ordered so that the lowest numbered node comes first. Requires the random engine to be initialized first
void generate_random_edge_connected_graph_set(const unsigned int &n_nodes, const unsigned int &n_graphs, std::vector<Edge_list> &graphs);

// Parses a graph from a line in graph6 format, which is the output format of nauty (described in lib/nauty/formats.txt). The edges have the lowest numbered node first, start at 0 and are in lexicographic order. Returns false if the line is not a valid graph6 graph with at most 62 nodes
bool parse_graph6(std::string const &line, unsigned int &n_nodes, Edge_list &edge_list);

// Returns a graph in the edge list format of the files in data/graphs/, "graph_num: a,b; c,d; ...", with nodes starting at 1. It can be read with simple_graph::parse_graph_from_line
std::string edge_list_to_line(unsigned long long const &graph_num, Edge_list const &edge_list);

// Translates all the graphs of n_nodes nodes in graph6_input, with one graph6 graph per line, to the edge list format of the files in data/graphs/ and writes them in output, numbered from 1. Returns the number of graphs, or -1 if a graph is not valid or could not be written
long long translate_graph6(std::FILE* graph6_input, unsigned int const &n_nodes, std::ostream &output);

// Generates all non-isomorphic graphs with n_nodes nodes using geng from nauty, restricted to connected graphs if connected is true, and saves them in data/graphs/connected/ or data/graphs/general/, to be read with for_all_graphs. If the file already exists it is kept, unless overwrite is true. Returns true if the file is available at the end.
// Requires geng to be compiled, by running "./configure" and "make geng" in lib/nauty. The graphs have the same order and labels as the lists from http://combos.org/nauty
bool generate_all_graphs(unsigned int const &n_nodes, bool const &connected, bool const &overwrite = false);

// Prompts for the number of vertices and the type of graphs, and saves all of them with generate_all_graphs
void generate_graph_list();

#endif