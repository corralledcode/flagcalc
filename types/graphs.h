//
// Created by peterglenn on 6/6/24.
//

#ifndef GRAPHS_H
#define GRAPHS_H

#pragma once

#include <iostream>
#include <ostream>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

#define GRAPH_PRECOMPUTECYCLESCNT 15
#define SIMPLEGRAPHS
#define BITPACKED

using vltype = std::string();

using BOOL_t = std::uint8_t;
using VERTEX_t = std::uint32_t; // bit-packed
constexpr VERTEX_t EMPTY_VERTEX = std::numeric_limits<VERTEX_t>::max();
using EDGE_t = std::uint64_t;
constexpr EDGE_t EMPTY_EDGE = std::numeric_limits<EDGE_t>::max();
using AUTCOUNT_t = size_t; // __uint128_t; // insane
constexpr AUTCOUNT_t EMPTY_AUT = std::numeric_limits<AUTCOUNT_t>::max();
using WORKSPACEINDEX_t = std::uint64_t;
constexpr WORKSPACEINDEX_t EMPTY_WORKSPACEINDEX = std::numeric_limits<WORKSPACEINDEX_t>::max();
using THREADINDEX_t = std::uint16_t; // should be enough threads, right?

// 1. Lightweight non-owning view (pass by value to CPU functions & CUDA kernels)
struct BitAdjMatrixView {
    uint64_t* __restrict__ data = nullptr;
    VERTEX_t dim = 0;
    size_t words_per_row = 0;

    HD inline void set_directed_edge(VERTEX_t u, VERTEX_t v) {
        data[static_cast<size_t>(u) * words_per_row + (v >> 6)] |= (1ULL << (v & 63));
    }

    // Clear bit to 0
    HD inline void clear_directed_edge(VERTEX_t u, VERTEX_t v) {
        data[static_cast<size_t>(u) * words_per_row + (v >> 6)] &= ~(1ULL << (v & 63));
    }

    // Optional: set bit to 1 or 0 based on a boolean (branchless)
    HD inline void write_directed_edge(VERTEX_t u, VERTEX_t v, bool exists) {
        size_t idx = static_cast<size_t>(u) * words_per_row + (v >> 6);
        uint64_t bit = 1ULL << (v & 63);
        data[idx] = (data[idx] & ~bit) | (static_cast<uint64_t>(exists) << (v & 63));
    }

    HD inline bool get_edge(VERTEX_t u, VERTEX_t v) const {
        return (data[static_cast<size_t>(u) * words_per_row + (v >> 6)] >> (v & 63)) & 1ULL;
    }
    // Undirected helpers (for simple graphs)
    HD inline void set_edge(VERTEX_t u, VERTEX_t v) {
#ifdef SIMPLEGRAPHS
        if (u == v) return;  // check for speed impact eventually
        set_directed_edge(u, v);
        set_directed_edge(v, u);
#else
        set_directed_edge(u,v);
#endif
    }

    HD inline void clear_edge(VERTEX_t u, VERTEX_t v) {
#ifdef SIMPLEGRAPHS
        clear_directed_edge(u, v);
        clear_directed_edge(v, u);
#else
        clear_directed_edge(u,v);
#endif
    }
    HD inline void write_edge(VERTEX_t u, VERTEX_t v, bool exists) {
#ifdef SIMPLEGRAPHS
        if (u == v) return;
        write_directed_edge(u, v, exists);
        write_directed_edge(v, u, exists);
#else
        write_directed_edge(u,v,exists);
#endif

    }

};

// 2. Host RAII owner (automatically calls std::free when it goes out of scope)
struct HostBitAdjMatrix {
    std::unique_ptr<uint64_t[], decltype(&std::free)> buffer{nullptr, &std::free};
    BitAdjMatrixView view{};

    explicit HostBitAdjMatrix(VERTEX_t dim) {
        size_t wpr = (static_cast<size_t>(dim) + 63) / 64;
        size_t total_words = static_cast<size_t>(dim) * wpr;
        uint64_t* raw = static_cast<uint64_t*>(std::calloc(total_words, sizeof(uint64_t)));
        buffer.reset(raw);
        view = BitAdjMatrixView{raw, dim, wpr};
    }
};

/////////////////////////////////////////////////////////////////

// 1. In case one gets nostalgic...  (choose between Bool and Bit in the "using ADJMATRIX_t" line below)

struct BoolAdjMatrixView {
    bool* __restrict__ data = nullptr;
    VERTEX_t dim = 0;

    HD inline void set_directed_edge(VERTEX_t u, VERTEX_t v) {
        data[u*dim + v] = true;
    }

    // Clear bit to 0
    HD inline void clear_directed_edge(VERTEX_t u, VERTEX_t v) {
        data[u*dim + v] = false;
    }

    // Optional: set bit to 1 or 0 based on a boolean (branchless)
    HD inline void write_directed_edge(VERTEX_t u, VERTEX_t v, bool exists) {
        data[u*dim + v] = exists;
    }

    HD inline bool get_edge(VERTEX_t u, VERTEX_t v) const {
        return data[u*dim + v];
    }
    // Undirected helpers (for simple graphs)
    HD inline void set_edge(VERTEX_t u, VERTEX_t v) {
#ifdef SIMPLEGRAPHS
        if (u == v) return;  // check for speed impact eventually
        set_directed_edge(u, v);
        set_directed_edge(v, u);
#else
        set_directed_edge(u,v);
#endif
    }

    HD inline void clear_edge(VERTEX_t u, VERTEX_t v) {
#ifdef SIMPLEGRAPHS
        clear_directed_edge(u, v);
        clear_directed_edge(v, u);
#else
        clear_directed_edge(u,v);
#endif
    }
    HD inline void write_edge(VERTEX_t u, VERTEX_t v, bool exists) {
#ifdef SIMPLEGRAPHS
        if (u == v) return;
        write_directed_edge(u, v, exists);
        write_directed_edge(v, u, exists);
#else
        write_directed_edge(u,v,exists);
#endif

    }

};

// 2. Host RAII owner (automatically calls std::free when it goes out of scope)
struct BoolAdjMatrix {
    std::unique_ptr<bool[], decltype(&std::free)> buffer{nullptr, &std::free};
    BoolAdjMatrixView view{};

    explicit BoolAdjMatrix(VERTEX_t dim) {
        size_t total_words = static_cast<size_t>(dim) * static_cast<size_t>(dim);
        bool* raw = static_cast<bool*>(std::calloc(total_words,sizeof(bool)));
        buffer.reset(raw);
        view = BoolAdjMatrixView{raw, dim};
    }
};



///////////////////////////////////////////////////////////////////////////////////////////////


#ifdef BITPACKED
using ADJMATRIX_t = HostBitAdjMatrix;
#else
using ADJMATRIX_t = BoolAdjMatrix;
#endif

class graph {
public:
    VERTEX_t dim;
    ADJMATRIX_t* am;
    graph(VERTEX_t dimin) : dim{dimin} {

        am = new ADJMATRIX_t(dim);
    }
    ~graph() {
        delete am;
    }
};

template< typename T >
class labelledgraph : public graph {
public:
    std::vector<T> vertexlabels;
    bool uselables = true;
    labelledgraph( const VERTEX_t dim, const bool& uselabels = true ) : graph( dim ) {}

};

using graphtype = labelledgraph<std::string>;
//using graphtype = labelledgraph<vltype>;

void osadjacencymatrix( std::ostream &os, const graphtype* g );

#define COMPUTENEIGHBORSCUTOFF EMPTY_EDGE

class neighbors {
public:
    graphtype* g;
    const VERTEX_t dim;
    VERTEX_t* neighborslist = nullptr;
    VERTEX_t* degrees = nullptr;
    VERTEX_t maxdegree;
    VERTEX_t* nonneighborslist = nullptr;
    const bool computeneighbors;
    bool computeneighborslist();
    bool CPUcomputeneighborslist();
    neighbors(graphtype* gin, const bool& computeneighbors = true) : dim{ gin->dim }, computeneighbors{computeneighbors} {
        g = gin;
        if (g == nullptr) {
            std::cout << "Can't create a neighbor object with a null graph\n";
            //dim = 0;
            maxdegree=0;
            return;
        }
        //dim = g->dim;
        maxdegree = 0;
        if (computeneighbors && dim < COMPUTENEIGHBORSCUTOFF)
        {
            neighborslist = (VERTEX_t*)calloc(dim * dim, sizeof(VERTEX_t));
            nonneighborslist = (VERTEX_t*)calloc(dim * dim, sizeof(VERTEX_t));
            degrees = (VERTEX_t*)calloc(dim,sizeof(VERTEX_t) );
            computeneighborslist();
        }
    }
    ~neighbors() {
        free(neighborslist);
        free(nonneighborslist);
        free(degrees);
    }

};

using neighborstype = neighbors;

struct FP {
    VERTEX_t v;
    FP* ns = nullptr; //neighbors
    VERTEX_t nscnt;  // note differs from parent's neighbor count because we are only considering non repeating walks
    FP* parent = nullptr;
    bool invert; // use non-neighbors if degree is more than half available
};


#ifdef BITPACKED

#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

inline graphtype* edgegraph(const neighborstype* ns)
{
    if (!ns || !ns->g) {
        return new graphtype(0);
    }

    const VERTEX_t n = ns->dim;
    const size_t wpr = ns->g->am->view.words_per_row;
    const uint64_t* __restrict adj = ns->g->am->view.data;

    // 1. Extract all undirected edges (i < j) directly from bit-packed rows
    std::vector<std::pair<VERTEX_t, VERTEX_t>> edges;
    edges.reserve(n * 2);

    for (VERTEX_t i = 0; i + 1 < n; ++i) {
        const uint64_t* __restrict row = adj + static_cast<size_t>(i) * wpr;
        const size_t start_w = i >> 6;

        for (size_t w = start_w; w < wpr; ++w) {
            uint64_t word = row[w];
            // Mask out bits <= i in the starting word so we only visit j > i
            if (w == start_w) {
                const unsigned shift = (i & 63) + 1;
                word = (shift >= 64) ? 0ULL : (word & (~0ULL << shift));
            }
            const size_t base = w << 6;
            while (word != 0) {
                const VERTEX_t j = static_cast<VERTEX_t>(base + std::countr_zero(word));
                if (j < n) {
                    edges.emplace_back(i, j);
                }
                word &= (word - 1);
            }
        }
    }

    const VERTEX_t m = static_cast<VERTEX_t>(edges.size());
    auto* gout = new graphtype(m);
    if (m <= 1) {
        return gout;
    }

    // 2. Group edge indices by incident vertex: every pair in `incident[v]` shares vertex `v`
    std::vector<std::vector<VERTEX_t>> incident(n);
    for (VERTEX_t e = 0; e < m; ++e) {
        incident[edges[e].first].push_back(e);
        incident[edges[e].second].push_back(e);
    }

    // 3. Connect only edge pairs that actually share an endpoint (zero false writes!)
    uint64_t* __restrict out_adj = gout->am->view.data;
    const size_t out_wpr = gout->am->view.words_per_row;

    for (VERTEX_t v = 0; v < n; ++v) {
        const auto& inc = incident[v];
        const size_t deg = inc.size();
        for (size_t a = 0; a + 1 < deg; ++a) {
            const VERTEX_t e1 = inc[a];
            uint64_t* __restrict row1 = out_adj + static_cast<size_t>(e1) * out_wpr;
            const size_t e1_w = e1 >> 6;
            const uint64_t e1_bit = 1ULL << (e1 & 63);

            for (size_t b = a + 1; b < deg; ++b) {
                const VERTEX_t e2 = inc[b];
                // Set both symmetric bits (e1, e2) and (e2, e1) directly
                row1[e2 >> 6] |= (1ULL << (e2 & 63));
                out_adj[static_cast<size_t>(e2) * out_wpr + e1_w] |= e1_bit;
            }
        }
    }

    return gout;
}


#else

inline graphtype* edgegraph( neighborstype* ns )
{

    std::vector<std::pair<VERTEX_t, VERTEX_t>> neighbors {};
    for (VERTEX_t i = 0; i+1 < ns->dim; ++i)
        for (VERTEX_t j = i+1; j < ns->dim; ++j)
            if (ns->g->am->view.get_edge(i,j))
                neighbors.emplace_back(i, j);
    VERTEX_t dim = neighbors.size();
    auto gout = new graphtype(dim);
    for (VERTEX_t k = 0; k+1 < dim; ++k)
    {
        for (int l = k+1; l < dim; ++l)
        {
            gout->am->view.write_edge(k,l, neighbors[k].first == neighbors[l].first
                                                || neighbors[k].first == neighbors[l].second
                                                || neighbors[k].second == neighbors[l].first
                                                || neighbors[k].second == neighbors[l].second);
        }
    }
    return gout;
}
#endif

inline std::vector<std::pair<VERTEX_t,VERTEX_t>> graphedges( graphtype* g ) {
    std::vector<std::pair<VERTEX_t,VERTEX_t>> edges {};
    VERTEX_t dim = g->dim;
    for (VERTEX_t i = 0; i+1 < dim; ++i)
        for (VERTEX_t j = i+1; j < dim; ++j)
            if (g->am->view.get_edge(i,j))
                edges.emplace_back(i, j);
    return edges;
}

inline std::vector<std::pair<VERTEX_t,VERTEX_t>> graphnonedges( graphtype* g ) {
    std::vector<std::pair<VERTEX_t,VERTEX_t>> nonedges {};
    int dim = g->dim;
    for (VERTEX_t i = 0; i+1 < dim; ++i)
        for (VERTEX_t j = i+1; j < dim; ++j)
            if (!g->am->view.get_edge(i,j))
                nonedges.emplace_back(i, j);
    return nonedges;
}
using graphmorphism = std::vector<std::pair<VERTEX_t,VERTEX_t>>;
std::int8_t cmpwalk( const neighbors& ns,  const FP& w1, const FP& w2 );
int FPcmp( const neighbors* ns1, const neighbors* ns2, const FP* w1, const FP* w2 );
void sortneighbors( neighbors* ns, FP* fps, VERTEX_t fpscnt );
void takefingerprint( const neighbors* ns, FP* fps, const VERTEX_t fpscnt, const bool& useinvert = true );
FP* startfingerprint( const neighborstype& ns, const bool& useinvert = true );
void freefps( FP* fps, VERTEX_t fpscnt );
void sortneighborslist( neighbors* nsptr );
VERTEX_t seqtoindex( VERTEX_t* seq, const WORKSPACEINDEX_t idx, const size_t sz );
bool isiso( const graphtype* g1, const graphtype* g2, const graphmorphism* map );
std::vector<graphmorphism>* enumisomorphismscore( const neighborstype* ns1, const neighborstype* ns2, const FP* fps1ptr, const FP* fps2ptr );
std::vector<graphmorphism>* enumisomorphisms( neighbors* ns1, neighbors* ns2 );
EDGE_t edgecnt( const graphtype* g );

VERTEX_t connectedcount( graphtype* g, neighborstype* ns, const VERTEX_t breaksize);

bool existsisocore( const neighbors* ns1, const neighbors* ns2, const FP* fp1, const FP* fp2);

bool existsiso( const neighbors* ns1, FP* fps1ptr, const neighbors* ns2);

bool existsiso2( const VERTEX_t* m1, const VERTEX_t* m2, const graphtype* g1, const neighbors* ns1, const graphtype* g2, const neighbors* ns2 );
// the only difference being that the latter has a different input set, and is more general

bool existsiso3(const int* m1, const int* m2, const graphtype* g1, neighbors* ns1, const graphtype* g2, neighbors* ns2 );
// used for debugging fingerprints, does same as existsiso2 except internally uses enumisomorphismscore instead of FPcmp

template <typename T, typename Predicate>
bool test_k_subsets_perm(const std::vector<T>& items, std::size_t k, Predicate test_fn) {
    const std::size_t n = items.size();
    if (k > n) return false;

    // Mask with k true values at the front, (n - k) false values at the back
    std::vector<std::uint8_t> mask(n, 0);
    std::fill(mask.begin(), mask.begin() + k, 1);

    std::vector<T> current_subset;
    current_subset.reserve(k);

    do {
        current_subset.clear();
        for (std::size_t i = 0; i < n; ++i) {
            if (mask[i]) {
                current_subset.push_back(items[i]);
            }
        }

        if (test_fn(current_subset)) {
            return true;
        }
    } while (std::prev_permutation(mask.begin(), mask.end()));
    return false;
}

void enumsizedsubsets(std::size_t sizestart, std::size_t sizeend, std::size_t* seq, std::size_t start, std::size_t stop, std::vector<std::size_t>* res);

bool embeds( const neighbors* ns1, FP* fps1ptr, const neighbors* ns2, const AUTCOUNT_t mincnt );

bool embedsquick( const neighbors* ns1, FP* fp, const neighbors* ns2, const AUTCOUNT_t mincnt );

bool embedsgenerousquick( const neighbors* ns1, FP* fp, const neighbors* ns2, const AUTCOUNT_t mincnt );
// i.e. non-induced (preserving adjacency but not necessarily non-adjacency

bool embedsgenerous( const neighbors* ns1, const neighbors* ns2 );

bool hastopologicalminorquick( const neighbors* ns1, const neighbors* ns2, const AUTCOUNT_t mincnt );

bool hastopologicalminorquick2( const neighbors* childns, const neighbors* parentns, const AUTCOUNT_t mincnt );

bool hastopologicalminorquick3( const neighbors* childns, const neighbors* parentns, const AUTCOUNT_t mincnt );

bool hastopologicalminorquick4( const neighbors* ns1, const neighbors* ns2, const AUTCOUNT_t mincnt );

bool hasminorquick( const neighbors* ns1, const neighbors* ns2, const AUTCOUNT_t mincnt );

bool hasminor2( const neighbors* ns1, const neighbors* ns2, const size_t mincnt );

AUTCOUNT_t embedscount( const neighbors* ns1, FP* fp, const neighbors* ns2);

int embedsgenerouscount( const neighbors* ns1, FP* fp, const neighbors* ns2);

// int hastopologicalminorcount( const neighbors* ns1, const neighbors* ns2 );

bool graphextendstotopologicalminor( const neighborstype& parentns,
        const VERTEX_t* vertices, const neighborstype& childns, const size_t mincnt );

bool kconnectedfn( graphtype* g, neighborstype* ns, const VERTEX_t k );

bool ledgeconnectedfn( graphtype* g, neighborstype* ns, const VERTEX_t k );

//bool areisomorphic( graphtype g1, graphtype g2, neighbors ns1, neighbors ns2 );

void osfingerprint( std::ostream &os, const neighbors* ns, const FP* fps, const VERTEX_t fpscnt );

void osfingerprintminimal( std::ostream &os, const neighbors* ns, const FP* fps, const VERTEX_t fpscnt );

void osadjacencymatrix( std::ostream &os, const graphtype* g );

void osneighbors( std::ostream &os, const neighbors* ns );

void osedges( std::ostream &os, const graphtype* g );

void osamedgesneighbors( std::ostream &os, const graphtype* g, const neighborstype* ns );

void osgraphmorphisms( std::ostream &os, const graphtype* g1, const graphtype* g2, const std::vector<graphmorphism>* maps );

void osmachinereadablegraph(std::ostream &os, graphtype* g);

void zerograph(graphtype* g);

size_t pathsbetweencount( graphtype* g, neighborstype* ns, VERTEX_t v1, VERTEX_t v2);

void pathsbetweentuples( graphtype* g, neighborstype* ns, VERTEX_t v1, VERTEX_t v2, std::vector<std::vector<VERTEX_t>>& out );

void pathbetweentuple( graphtype* g, neighborstype* ns, VERTEX_t v1, VERTEX_t v2, std::vector<VERTEX_t>& out );

void shortpathbetweentuple( const graphtype* g, const neighborstype* ns, const VERTEX_t v1, const VERTEX_t v2, std::vector<VERTEX_t>& out );

AUTCOUNT_t cyclesvcount( graphtype* g, neighborstype* ns, VERTEX_t v1 );

void cyclesvset( const graphtype* g, const neighborstype* ns, VERTEX_t v, std::vector<std::vector<VERTEX_t>>& out );

graphtype* findedgesgivenvertexset( graphtype* g, std::vector<VERTEX_t> vs);

graphtype* findedgesgivenedgeset( graphtype* g, std::vector<std::pair<VERTEX_t,VERTEX_t>> es);

size_t pathsbetweenmin( graphtype* g, neighborstype* ns, VERTEX_t v1, VERTEX_t v2, const size_t min);

VERTEX_t connectedsubsetcount(graphtype *g, neighborstype *ns, bool* vertices, const VERTEX_t breaksize);

graphtype* cyclegraph( const VERTEX_t dim );

void cyclesset( graphtype* g, neighborstype* ns, std::vector<std::vector<VERTEX_t>>& out );

AUTCOUNT_t cyclescount( graphtype* g, neighborstype* ns );

std::vector<std::vector<VERTEX_t>> walks( const graphtype* g, const neighborstype* ns, const AUTCOUNT_t n, const VERTEX_t a, const VERTEX_t b );

void copygraph( const graphtype* g1, graphtype* g2 );

std::vector<std::vector<VERTEX_t>> getpermutations( const VERTEX_t i );

void verticesconnectedmatrix( BOOL_t* out, const graphtype* g, const neighborstype* ns  );

void verticesconnectedlist( const graphtype* g, const neighborstype* ns, VERTEX_t* partitions, VERTEX_t* pindices  );

void CUDAverticesconnectedmatrix( bool* out, const graphtype* g, const neighborstype* ns );

void connectedpartition(graphtype *g, neighborstype *ns, std::vector<BOOL_t*>& outv);

void CUDAconnectedpartition( const graphtype* g, const neighborstype* ns, std::vector<bool*>& outv );

graphtype* graphcomplement( const graphtype* g, const neighborstype* ns );


#endif //GRAPHS_H
