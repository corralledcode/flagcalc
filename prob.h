//
// Created by peterglenn on 6/10/24.
//

#ifndef PROB_H
#define PROB_H
#include <future>
#include <iostream>
#include <random>
#include <iostream>
#include <string>
#include <cstring>
#include <set>
#include <setjmp.h>

#include "asymp.h"
#include "types/graphs.h"

#define RANDOMRANGE 1000000000
#define RANDOMRANGEdouble 1000000000.0

using weightstype = std::vector<double>;

class abstractrandomgraph {
public:
    virtual std::string shortname() {return "_arg";};
    std::string name;

    virtual void randomgraph( graphtype* gptr ) {}
    virtual std::vector<graphtype*> randomgraphs( const int cnt ) { return {};}
    abstractrandomgraph(const std::string namein) : name{namein} {}
};

class abstractparameterizedrandomgraph : public abstractrandomgraph {
public:
    unsigned thread_count = std::thread::hardware_concurrency();

    std::vector<std::string> ps;
    virtual void setparams( std::vector<std::string>& psin ) {
        ps = psin;
    }
    abstractparameterizedrandomgraph(const std::string namein) : abstractrandomgraph(namein) {}
};

class legacyabstractrandomgraph : public abstractrandomgraph {
public:
    std::vector<graphtype*> randomgraphsinternal(const int dim, const double edgecnt, const int cnt) {
        std::vector<graphtype*> res {};
        res.resize(cnt);
        for (VERTEX_t i = 0; i < cnt; ++i) {
            graphtype* rg = new graphtype(dim);
            randomgraph(rg,edgecnt);
            res[i] = rg;
        }
        return res;
    }


    virtual void randomgraph( graphtype* gptr, const double edgecnt ) {};
    /* The rules for the above virtual function: it must not modify the object's variables
     * lest it create a contention when threaded. Use local variables instead,
     * e.g. such as _edgecnt; just use the local version of it. */

    std::vector<graphtype*> randomgraphs( const int dim, const double edgecnt, const int cnt, const unsigned thread_count ) {
        // unsigned const thread_count = std::thread::hardware_concurrency();
        //unsigned const thread_count = 1;

        double section = double(cnt)/double(thread_count);
        // Note: MUST play safe in the abstractrandomgraph class so it won't contend

        std::vector<std::future<std::vector<graphtype*>>> t {};
        t.resize(thread_count);
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            const int startidx = int(j*section);
            const int stopidx = int((j+1.0)*section);

            t[j] = std::async(&legacyabstractrandomgraph::randomgraphsinternal,this,dim,edgecnt,stopidx - startidx);
        }
        std::vector<std::vector<graphtype*>> gvv {};
        gvv.resize(thread_count);
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            gvv[j] = t[j].get();
        }
        std::vector<graphtype*> res {};
        res.resize(cnt);
        //std::cout << (thread_count-1)*section + int(section) << "<-- highest index\n";
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            //std::cout<<"section " << section << " , j*section  ="<< j*section << "\n";
            for (VERTEX_t i = 0; i < gvv[j].size(); ++i) {
                res[int(j*section + i)] = gvv[j][i];
                //res.push_back(gvv[j][i]);
            }
        }
        return res;
    }

    legacyabstractrandomgraph(std::string namein) : abstractrandomgraph(namein) {}
};

/*
class abstractrandomgraph {

    std::vector<graphtype*> randomgraphsinternal(const int dim, const double edgecnt, const int cnt) {
        std::vector<graphtype*> res {};
        res.resize(cnt+1);
        for (VERTEX_t i = 0; i < cnt+1; ++i) {
            graphtype* rg = new graphtype(dim);
            randomgraph(rg,edgecnt);;
            res[i] = rg;
        }
        return res;
    }

public:
    virtual std::string shortname() {return "";};
    std::string name;

    virtual void randomgraph( graphtype* gptr, const double edgecnt ) {};
    //* The rules for the above virtual function: it must not modify the object's variables
    // * lest it create a contention when threaded. Use local variables instead,
    // * e.g. such as _edgecnt; just use the local version of it.

    std::vector<graphtype*> randomgraphs( const int dim, const double edgecnt, const int cnt ) {
        unsigned const thread_count = std::thread::hardware_concurrency();
        //unsigned const thread_count = 1;

        double section = double(cnt)/double(thread_count);
        // Note: MUST play safe in the abstractrandomgraph class so it won't contend

        std::vector<std::future<std::vector<graphtype*>>> t {};
        t.resize(thread_count);
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            t[j] = std::async(&abstractrandomgraph::randomgraphsinternal,this,dim,edgecnt,section);
        }
        std::vector<std::vector<graphtype*>> gvv {};
        gvv.resize(thread_count);
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            gvv[j] = t[j].get();
        }
        std::vector<graphtype*> res {};
        res.resize(cnt);
        //std::cout << (thread_count-1)*section + int(section) << "<-- highest index\n";
        for (VERTEX_t j = 0; j < thread_count; ++j) {
            //std::cout<<"section " << section << " , j*section  ="<< j*section << "\n";
            for (VERTEX_t i = 0; i < gvv[j].size(); ++i) {
                res[int(j*section + i)] = gvv[j][i];
                //res.push_back(gvv[j][i]);
            }
        }
        return res;
    }

    abstractrandomgraph() {};
    ~abstractrandomgraph() {};


};*/

/*
class abstractrandomgraphptrtof : public abstractrandomgraph {
public:
    void (*randomgraphfunc)(graph* gptr, double edgecnt);

    void randomgraph( graph* gptr, double edgecnt ) override {
        abstractrandomgraph::randomgraph(gptr, edgecnt);
        randomgraphfunc(gptr,edgecnt);
    }
};*/

// E.G. a non-OOP function for use with abstractrandomgraphptrtof

/*
inline void stdrandomgraphfunc( graph* gptr, double edgecnt ) {
    std::random_device dev;
    std::mt19937 rng(dev());
    std::uniform_int_distribution<std::mt19937::result_type> dist10000(0,RANDOMRANGE-1);
    for (int n = 0; n < gptr->dim; ++n) {
        gptr->adjacencymatrix[n*gptr->dim + n] = 0;
        for (VERTEX_t i = n+1; i < gptr->dim; ++i) {
            gptr->adjacencymatrix[n*gptr->dim + i] = (dist10000(rng) < (RANDOMRANGE*double(edgecnt)/(gptr->dim * (gptr->dim-1)/2.0)));
            gptr->adjacencymatrix[i*gptr->dim + n] = gptr->adjacencymatrix[n*gptr->dim+i];
        }
    }

}*/

class legacystdrandomgraph : public legacyabstractrandomgraph {
    double _edgecnt;
public:
    std::string shortname() {return "r1";};
    legacystdrandomgraph() : legacyabstractrandomgraph("random graph with edgecnt probability") {}
    virtual void randomgraph( graphtype* gptr, double edgecnt ) override {
        legacyabstractrandomgraph::randomgraph(gptr,edgecnt);
        //name = "random graph with edgecnt probability " + std::to_string(_edgecnt);
        //_edgecnt = edgecnt;

        if (edgecnt >= RANDOMRANGE) {
            std::cout << "r1: edgecnt must be less than RANDOMRANGE, = " << RANDOMRANGE << "\n";
            exit(1);
        }

        std::random_device dev;
        std::mt19937 rng(dev());
        std::uniform_int_distribution<std::mt19937::result_type> dist10000(0,RANDOMRANGE-1);
        const unsigned int upperlimit = RANDOMRANGE*double(edgecnt)/(gptr->dim * (gptr->dim-1)/2.0);
        for (VERTEX_t n = 0; n < gptr->dim; ++n) {
            for (VERTEX_t i = n+1; i < gptr->dim; ++i) {
                gptr->am->view.write_edge(n,i,(dist10000(rng) < upperlimit));
            }
        }
    }
};

class legacyrandomgraphonnedges : public legacyabstractrandomgraph {
    int _edgecnt;
public:
    std::string shortname() {return "r2";}
    legacyrandomgraphonnedges() : legacyabstractrandomgraph("random graph with given edgecnt") {}
    void randomgraph( graphtype*  gptr, double edgecnt ) {
        //_edgecnt = (int)edgecnt;
        //name = "random graph with edgecnt == " + std::to_string(edgecnt);
        if ((edgecnt > (gptr->dim * gptr->dim / 2)) || (edgecnt >= RANDOMRANGEdouble)) {
            std::cout << "Too many edges requested of randomgraph: either above graph's size or above RANDOMRANGEdouble, = " << RANDOMRANGEdouble << "\n";
            exit(1);
        }
        std::random_device dev;
        std::mt19937 rng(dev());
        std::uniform_int_distribution<std::mt19937::result_type> dist10000(0,RANDOMRANGE-1);
        for (VERTEX_t n = 0; n < gptr->dim; ++n) {
            for (VERTEX_t i = n+1; i < gptr->dim; ++i) {
                gptr->am->view.clear_edge(n,i);
            }
        }
        int n = 0;

        while (n < edgecnt) {
            auto v1 = static_cast<VERTEX_t>((double)dist10000(rng) * (double)(gptr->dim) / RANDOMRANGEdouble);
            auto v2 = static_cast<VERTEX_t>((double)dist10000(rng) * (double)(gptr->dim) / RANDOMRANGEdouble);
            if ((v1 != v2) && !gptr->am->view.get_edge(v1,v2)) {
                gptr->am->view.set_edge(v1,v2);
                ++n;
            }
        }
    }
};


class legacyrandomconnectedgraphfixededgecnt : public legacyabstractrandomgraph {
    int _edgecnt;

public:
    std::string shortname() {return "r3";}
    legacyrandomconnectedgraphfixededgecnt() : legacyabstractrandomgraph("random connected graph with given fixed edge count (ignoring unconnected outliers)") {}
    void randomgraph( graphtype* gptr, double edgecnt ) {
        //_edgecnt = edgecnt;
        //name = "random connected graph with fixed edge count " + std::to_string(_edgecnt) + " (ignoring unconnected outliers)";
        if (edgecnt == 0)
            return;
        if (edgecnt >= static_cast<EDGE_t>((gptr->dim * (gptr->dim - 1) / 2))) {
            //populate entire adjacency matrix
            for (VERTEX_t i = 0; i < gptr->dim; ++i) {
                for (VERTEX_t j = i+1; j < gptr->dim; ++j) {
                    gptr->am->view.set_edge(i,j);
                }
                return;
            }
        }
        std::random_device dev;
        std::mt19937 rng(dev());
        std::uniform_int_distribution<std::mt19937::result_type> dist10000(0,RANDOMRANGE-1);
        auto v1 = static_cast<VERTEX_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(gptr->dim) / RANDOMRANGEdouble);
        VERTEX_t v2 = v1;
        while (v2 == v1) {
            v2 = static_cast<VERTEX_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(gptr->dim) / RANDOMRANGEdouble);
        }
        bool* visited = new bool[gptr->dim];
        for (VERTEX_t i = 0; i < gptr->dim; ++i) {
            visited[i]=false;
        }
        visited[v1] = true;
        visited[v2] = true;
        VERTEX_t visitedcnt = 2;
        gptr->am->view.set_edge(v1,v2);
        EDGE_t cnt = edgecnt-1;
        while (cnt > 0) {
            VERTEX_t candidatev1index = static_cast<VERTEX_t>(static_cast<double>((dist10000(rng)) * static_cast<double>(visitedcnt)) / RANDOMRANGEdouble);
            EDGE_t cnt2 = 0;
            VERTEX_t i = EMPTY_VERTEX;
            while (cnt2 <= candidatev1index) {
                i = i == EMPTY_VERTEX ? 0 : i+1;
                if (visited[i]) {
                    cnt2++;
                }
            }
            VERTEX_t candidatev1 = i;
            //std::cout << "candidatev1 == i == " << i << "\n";
            VERTEX_t candidatev2 = candidatev1;
            while (candidatev2 == candidatev1) {
                candidatev2 = static_cast<VERTEX_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(gptr->dim) / RANDOMRANGEdouble);
            }
            if ((candidatev2 >= gptr->dim) || (candidatev1 >= gptr->dim))
                std::cout << "ERROR\n";
            if (!visited[candidatev2]) {
                visitedcnt++;
                visited[candidatev2] = true;
            }
            if (!gptr->am->view.get_edge(candidatev1,candidatev2)) {
                gptr->am->view.set_edge(candidatev1,candidatev2);
                cnt--;
            }
        }
        delete[] visited;
    }
};

class legacyrandomconnectedgraph : public legacyabstractrandomgraph {
    int _edgecnt;
public:
    std::string shortname() {return "r4";}
    legacyrandomconnectedgraph() : legacyabstractrandomgraph("random connected graph (algorithm does not find all such graphs...) with given edgecnt") {}
    void randomgraph( graphtype*  gptr, double edgecnt ) override {
        legacyabstractrandomgraph::randomgraph(gptr, edgecnt);
        //_edgecnt = (int)edgecnt;
        //name = "random connected graph (algorithm does not find all such graphs...) edgecnt == " + std::to_string(_edgecnt);
        if (gptr->dim == 0)
            return;
        std::random_device dev;
        std::mt19937 rng(dev());
        std::uniform_int_distribution<std::mt19937::result_type> dist10000(0,RANDOMRANGE-1);
        auto v1 = static_cast<VERTEX_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(gptr->dim) / RANDOMRANGEdouble);
        VERTEX_t v2 = v1;
        while (v2 == v1) {
            v2 = static_cast<VERTEX_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(gptr->dim) / RANDOMRANGEdouble);
        }
        auto visited = new bool[gptr->dim];
        for (VERTEX_t i = 0; i < (gptr->dim); ++i) {
            visited[i]=false;
        }
        visited[v1] = true;
        visited[v2] = true;
        VERTEX_t visitedcnt = 2;
        gptr->am->view.set_edge(v1,v2);
        while (visitedcnt<gptr->dim) {
            auto candidatev1index = static_cast<VERTEX_t>(static_cast<double>((dist10000(rng)) * static_cast<double>(visitedcnt)) / RANDOMRANGEdouble);
            VERTEX_t cnt2 = 0;
            VERTEX_t i = EMPTY_VERTEX;
            while (cnt2 <= candidatev1index) {
                i = i == EMPTY_VERTEX ? 0 : i + 1;
                if (visited[i]) {
                    cnt2++;
                }
            }
            VERTEX_t candidatev1 = i;
            //std::cout << "candidatev1 == i == " << i << "\n";
            VERTEX_t candidatev2 = candidatev1;
            while (candidatev2 == candidatev1) {
                candidatev2 = static_cast<VERTEX_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(gptr->dim) / RANDOMRANGEdouble);
            }
            if ((candidatev2 >= gptr->dim) || (candidatev1 >= gptr->dim))
                std::cout << "ERROR\n";
            if (!visited[candidatev2]) {
                visitedcnt++;
                visited[candidatev2] = true;
            }
            if (!gptr->am->view.get_edge(candidatev1,candidatev2)) {
                gptr->am->view.set_edge(candidatev1,candidatev2);
            }
        }
        delete[] visited;
    }
};



inline std::vector<weightstype> computeweights(int n) {
    std::vector<weightstype> res {};
    for (VERTEX_t i = 0; i < n; ++i) {
        weightstype thisweights {};
        double weight = 1.0;
        for (int k = 0; k < i; ++k) {
            weight = weight/2.0;
            thisweights.push_back(weight);
        }
        weightstype tmpweights {};
        for (int k = 1; k <= i; ++k) {
            tmpweights.push_back(thisweights[i-k]);
        }
        res.push_back(tmpweights);
        //for (VERTEX_t i = 0; i < tmpweights.size(); ++i)
        //    std::cout << i << " with prob " << tmpweights[i] << ", ";
        //std::cout << "\n";
    }
    return res;
}

class legacyweightedrandomconnectedgraph : public legacyabstractrandomgraph {
    //std::vector<weightstype> _weights;
public:
    std::string shortname() {return "r5";}
    legacyweightedrandomconnectedgraph() : legacyabstractrandomgraph("random connected graph with balanced/weighted search") {}
    void randomgraph( graphtype*  gptr, double edgecnt ) {
        std::vector<weightstype> weights = computeweights(gptr->dim); // obviously would be nice to only do this once per dim...
        //name = "random connected graph with balanced/weighted search";
        for (VERTEX_t i = 0; i < gptr->dim; ++i) {
            for (VERTEX_t j = 0; j < gptr->dim; ++j) {
                gptr->am->view.clear_edge(i,j);
            }
        }
        if (gptr->dim == 0)
            return;
        std::random_device dev;
        std::mt19937 rng(dev());
        std::uniform_int_distribution<std::mt19937::result_type> dist10000(0,RANDOMRANGE-1);
        auto v1 = static_cast<VERTEX_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(gptr->dim) / RANDOMRANGEdouble);
        VERTEX_t v2 = v1;
        while (v2 == v1) {
            v2 = (VERTEX_t)((double)dist10000(rng) * (double)(gptr->dim)/RANDOMRANGEdouble);
        }
        bool* visited = new bool[gptr->dim];
        for (VERTEX_t i = 0; i < (gptr->dim); ++i) {
            visited[i]=false;
        }
        visited[v1] = true;
        visited[v2] = true;
        int visitedcnt = 2;
        gptr->am->view.set_edge(v1,v2);
        VERTEX_t lastv1 = v1;
        while (visitedcnt < gptr->dim) {
            int tmprnd = dist10000(rng);
            VERTEX_t candidatev1index = 0;
            while (candidatev1index < visitedcnt-1 && tmprnd > RANDOMRANGEdouble*weights[visitedcnt][candidatev1index+1])
                ++candidatev1index;
            if (candidatev1index > visitedcnt-1) {
                std::cout << "Error in candidatev1index\n";
                return;
            }

            //vertextype candidatev1index = (vertextype)(double((dist10000(rng)) * double(visitedcnt))/10000.0);


            int cnt2 = 0;
            VERTEX_t i = -1;
            while (cnt2 <= candidatev1index) {
                ++i;
                if (visited[i]) {
                    cnt2++;
                }
            }
            VERTEX_t candidatev1 = i;
            //std::cout << "candidatev1 == i == " << i << "\n";
            VERTEX_t candidatev2 = candidatev1;
            while (candidatev2 == candidatev1) {
                candidatev2 = (VERTEX_t)((double)dist10000(rng) * (double)(gptr->dim)/RANDOMRANGEdouble);
            }
            if ((candidatev2 >= gptr->dim) || (candidatev1 >= gptr->dim))
                std::cout << "ERROR in exceeding dim\n";
            if (!visited[candidatev2]) {
                visitedcnt++;
                visited[candidatev2] = true;
            }
            if (!gptr->am->view.get_edge(candidatev1,candidatev2)) {
                gptr->am->view.set_edge(candidatev1,candidatev2);
            }
            lastv1 = candidatev2;
        }
        if (dist10000(rng) > RANDOMRANGEdouble/2.0) {
            auto lastv2 = static_cast<VERTEX_t>(static_cast<double>(dist10000(rng)) * static_cast<double>(gptr->dim) / RANDOMRANGEdouble);
            if (lastv1 != lastv2) {
                gptr->am->view.set_edge(lastv1,lastv2);

            }
        }
        delete visited;
    }

};

int samplematchingrandomgraphs( abstractparameterizedrandomgraph* rg, std::vector<std::string> rgparams, int outof );

std::vector<graphtype*> randomgraphs( abstractparameterizedrandomgraph* rg, std::vector<std::string> rgparams, int dim );
/*

void randomgraph( graphtype*  gptr, const double edgecnt ); // legacy replaced as above by class

void randomconnectedgraphfixededgecnt( graphtype*  gptr, const int edgecnt ); // legacy replaced as above by class

void randomconnectedgraph( graphtype*  gptr );  // legacy replaced as above by class
*/

template<typename T>
class legacyrandomgraph : public abstractparameterizedrandomgraph {
protected:
    T* legacyrandomgraphptr {};
public:
    std::string shortname() {return legacyrandomgraphptr->shortname();}

    void randomgraph(graphtype *gptr) override {
        legacyrandomgraphptr->randomgraph(gptr,stoi(ps[1]));
    }
    std::vector<graphtype*> randomgraphs(const int cnt) override {
        int dim;
        double edgecnt;
        if (ps.size()>1)
            dim = stoi(ps[1]);
        if (ps.size()>2)
            edgecnt = stof(ps[2]);
        return legacyrandomgraphptr->randomgraphs(dim,edgecnt,cnt,thread_count);
    }

    legacyrandomgraph() : legacyrandomgraphptr{new T}, abstractparameterizedrandomgraph("legacy random graph") {
        name = legacyrandomgraphptr->name;
    }
    ~legacyrandomgraph() {
        delete legacyrandomgraphptr;
    }
};

class randomregulargraph : public legacyabstractrandomgraph
{
public:

    virtual std::string shortname() {return "rreg";};

    struct Edge {
        int u, v;
        // Operator to keep edges ordered uniformly (smaller vertex first)
        bool operator<(const Edge& other) const {
            if (u != other.u) return u < other.u;
            return v < other.v;
        }
    };

    void randomgraph(graphtype *gptr, double deg) override
    {
        auto n = gptr->dim;
        auto d = (int)deg;
        if (d*n % 2 == 1 || d >= n)
        {
            std::cerr << "ERROR requesting random regular graph with dim*degree not an even number, or degree too large\n";
            exit(1);
        }
        std::random_device rd;
        std::mt19937 g(rd());

        while (true) // internet sourced code
        {
            // Step 1: Create a pool of stubs (n vertices, each repeated d times)
            std::vector<int> stubs;
            stubs.reserve(n * d);
            for (VERTEX_t i = 0; i < n; ++i) {
                for (VERTEX_t j = 0; j < d; ++j) {
                    stubs.push_back(i);
                }
            }

            // Step 2: Randomly shuffle the stubs to form random pairings
            std::shuffle(stubs.begin(), stubs.end(), g);

            std::set<Edge> unique_edges;
            bool is_simple = true;

            // Step 3: Pair consecutive elements and check for validity
            for (size_t i = 0; i < stubs.size(); i += 2) {
                int u = stubs[i];
                int v = stubs[i + 1];

                // Condition 1: No self-loops
                if (u == v) {
                    is_simple = false;
                    break;
                }

                // Standardize edge representation (u < v)
                Edge edge = {std::min(u, v), std::max(u, v)};

                // Condition 2: No multi-edges
                if (unique_edges.count(edge)) {
                    is_simple = false;
                    break;
                }

                unique_edges.insert(edge);
            }
            // If the generated graph is simple, convert it to an adjacency list and return
            if (is_simple) {
                const size_t dim = static_cast<size_t>(gptr->dim);
                const size_t wpr = gptr->am->view.words_per_row;

                // 1. Zero the bit-packed buffer (`dim * words_per_row` 64-bit words)
                if (dim > 0 && gptr->am->view.data) {
                    std::fill_n(gptr->am->view.data, dim * wpr, 0ULL);
                }
                for (const auto& edge : unique_edges) {
                    gptr->am->view.set_edge(edge.u, edge.v);
                }
                return;
            }
            // Otherwise, the loop continues and restarts the matching process
        }
    }

    randomregulargraph() : legacyabstractrandomgraph("Random regular graph" )
    {}
};


#endif //PROB_H
