// Checks the translation from the graph6 format of nauty to the edge list format of data/graphs/.
// From StabilizerStates/, after running build.sh in DiscreteSpace (-march=native must match the library):
//   g++ -I ../lib/eigen -I../DiscreteSpace/include -I. -O2 -march=native -fopenmp -std=c++23 tests/test_graph_generator.cpp graph.cpp graph_generator.cpp ../DiscreteSpace/build/libdiscrete_space.a -o test_graph_generator.exe && ./test_graph_generator.exe
#include<cstdio>
#include<random>
#include<sstream>
#include<string>
#include "graph.h"
#include "graph_generator.h"

static int failures = 0;

static void check(const std::string &name, const bool &passed) {
    if (!passed) {
        failures++;
        std::printf("FAIL %s\n", name.c_str());
    }
}

// graph6 encoding, written directly from lib/nauty/formats.txt
static std::string to_graph6(const unsigned int &n, const simple_graph &graph) {
    std::string bits, res(1, static_cast<char>(n + 63));
    for (unsigned int b = 1; b < n; b++)
        for (unsigned int a = 0; a < b; a++)
            bits += graph.get_adj()(a, b) ? '1' : '0';
    while (bits.size() % 6) bits += '0';
    for (std::size_t j = 0; j < bits.size(); j += 6)
        res += static_cast<char>(std::stoi(bits.substr(j, 6), nullptr, 2) + 63);
    return res;
}

int main() {
    unsigned int n = 0;
    Edge_list edges;
    // Example in formats.txt
    check("formats.txt example", parse_graph6("DQc\n", n, edges) && n == 5 && edges == Edge_list{{0, 2}, {0, 4}, {1, 3}, {3, 4}});
    check("line format", edge_list_to_line(7, edges) == "7: 1,3; 1,5; 2,4; 4,5");
    check("graph without edges", parse_graph6("C?", n, edges) && n == 4 && edges.empty() && edge_list_to_line(1, edges) == "1:");
    check("single node", parse_graph6("@", n, edges) && n == 1 && edges.empty());
    for (const char* invalid : {"", "\n", "DQ", "DQcc", "D c", ">>graph6<<", ":An", "~??"})
        check(std::string("invalid line ") + invalid, !parse_graph6(invalid, n, edges));

    // Random graphs, from the adjacency matrix to graph6, to the edge list format and back
    std::mt19937 engine(1);
    for (unsigned int size = 2; size <= 30; size++)
        for (int repetition = 0; repetition < 20; repetition++) {
            simple_graph graph(size, false), parsed(size, false);
            for (unsigned int a = 0; a < size; a++)
                for (unsigned int b = a + 1; b < size; b++)
                    if (engine() % 20 < static_cast<unsigned int>(repetition)) graph.add_edge(a, b);
            check("parse", parse_graph6(to_graph6(size, graph), n, edges) && n == size);
            parsed.parse_graph_from_line(edge_list_to_line(1, edges));
            bool equal = true;
            for (unsigned int a = 0; a < size; a++) equal &= parsed.get_adj()[a] == graph.get_adj()[a];
            check("round trip with " + std::to_string(size) + " nodes", equal);
        }

    // Whole streams
    std::FILE* file = std::tmpfile();
    std::fputs("B?\nBO\nBW\nBw\n", file);
    std::rewind(file);
    std::ostringstream output;
    check("stream", translate_graph6(file, 3, output) == 4 && output.str() == "1:\n2: 1,3\n3: 1,3; 2,3\n4: 1,2; 1,3; 2,3\n");
    std::rewind(file);
    check("stream with another number of nodes", translate_graph6(file, 4, output) == -1);
    std::fclose(file);

    if (failures) std::printf("%d checks FAILED\n", failures);
    else std::printf("All checks passed\n");
    return failures != 0;
}
