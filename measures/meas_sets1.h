//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_MEAS_SETS1_H
#define FLAGCALC_MEAS_SETS1_H

#include "meas_sets0.h"
#include "setitr/setitr_derived2.h"




#include <algorithm>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <vector>

class Permset : public set
{
private:
    static size_t compute_factorial(size_t n) noexcept {
        size_t res = 1;
        for (size_t i = 2; i <= n; ++i) {
            res *= i;
        }
        return res;
    }

public:
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        if (ps.size() != 1 || !ps[0] || !ps[0]->seti) {
            std::cerr << "Error in Permset::takemeas\n";
            exit(1);
        }

        // 1. Collect & deduplicate input set elements once
        auto itr = ps[0]->seti->getitrpos(false);
        std::vector<const valms*> elems;
        elems.reserve(ps[0]->seti->getsize());

        bool allint = true;
        while (!itr.ended()) {
            const valms& item = itr.getnext();
            bool dup = false;
            for (const valms* existing : elems) {
                if (mtareequalgenerous(*existing, item)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                elems.push_back(&item);
                allint = allint && (item.t == mtdiscrete);
            }
        }

        const size_t n = elems.size();
        if (n == 0) {
            // 1 empty permutation tuple: { () }
            std::vector<valms> single_empty(1);
            single_empty[0].t = mttuple;
            single_empty[0].seti = make_setitr<setitr>();
            return make_setitr<setitr>(std::move(single_empty));
        }

        const size_t total_perms = compute_factorial(n);
        std::vector<valms> totalitylocal;
        totalitylocal.reserve(total_perms); // Pre-reserve exact n! capacity -> zero reallocations!

        if (allint) {
            // Fast integer path: sort values directly and permute a single `std::vector<EDGE_t>` in place
            std::vector<EDGE_t> current_perm(n);
            for (size_t i = 0; i < n; ++i) {
                current_perm[i] = static_cast<EDGE_t>(elems[i]->v.iv);
            }
            std::sort(current_perm.begin(), current_perm.end());

            do {
                auto slice = std::make_unique<EDGE_t[]>(n);
                std::copy_n(current_perm.data(), n, slice.get());

                valms& slot = totalitylocal.emplace_back();
                slot.t = mttuple;
                slot.seti = make_setitr<setitrtuple<EDGE_t>>(n, std::move(slice));
            } while (std::next_permutation(current_perm.begin(), current_perm.end()));
        } else {
            // General element path: permute indices [0 .. n - 1] in place
            std::vector<size_t> perm_idx(n);
            std::iota(perm_idx.begin(), perm_idx.end(), 0);

            do {
                std::vector<valms> tuple_elems;
                tuple_elems.reserve(n);
                for (size_t i = 0; i < n; ++i) {
                    tuple_elems.push_back(*elems[perm_idx[i]]);
                }

                valms& slot = totalitylocal.emplace_back();
                slot.t = mttuple;
                slot.seti = make_setitr<setitr>(std::move(tuple_elems));
            } while (std::next_permutation(perm_idx.begin(), perm_idx.end()));
        }

        return make_setitr<setitr>(std::move(totalitylocal));
    }

    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        return this->takemeas(EMPTY_WORKSPACEINDEX, ps);
    }

    Permset(mrecords* recin) : set(recin, "Perms", "Set of permutation tuples")
    {
        nps.add_parameter(mtset, "set");
        bindnamedparams();
    }
};




/*
class Permset : public set
{
public:

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        // if (res)
            // for (auto v : res->totality)
                // delete v.seti;

        if (ps.size() == 1)
        {
            auto itr = ps[0]->seti->getitrpos(false);
            std::vector<valms> v {};
            bool allint = true;
            int maxint = -1;
            while (!itr.ended())
            {
                v.push_back(itr.getnext());
                allint = allint && v[v.size()-1].t == mtdiscrete; // && v[v.size()-1].v.iv >= 0;
                // if (allint)
                    // maxint = maxint < v[v.size()-1].v.iv ? v[v.size()-1].v.iv : maxint;
            }
            // delete itr;
            if (v.size() == 0)
                return make_setitr<setitr>();
            std::vector<std::vector<VERTEX_t>> ps;
            if (v.size() == 0)
                ps.clear();
            else
                ps = getpermutations(v.size());

            std::vector<valms> totalitylocal {};
            if (!allint)
                for (auto p : ps)
                {
                    std::vector<valms> tot {};
                    for (auto i : p)
                        tot.push_back(v[i]);
                    valms v2;
                    v2.t = mttuple;
                    v2.seti = make_setitr<setitr>(tot);
                    totalitylocal.push_back(v2);
                }
            else
            {
                for (auto p : ps)
                {
                    std::vector<EDGE_t> tot {};
                    for (auto i : p)
                        tot.push_back(v[i].v.iv);
                    valms v2;
                    v2.t = mttuple;
                    v2.seti = make_setitr<setitrtuple<EDGE_t>>(tot);
                    totalitylocal.push_back(v2);
                }
            }

            auto res = make_setitr<setitr>(totalitylocal);
            return res;
        }
        std::cerr << "Error in Permset::takemeas\n";
        exit(1);
        return nullptr;;
    }
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        return this->takemeas(EMPTY_WORKSPACEINDEX,ps);
    }

    Permset( mrecords* recin ) : set(recin,"Perms", "Set of permutation tuples")
    {
        // valms v {};
        // v.t = mtset;
        nps.add_parameter(mtset,"set");
        bindnamedparams();
    }
};
*/

class nWalksvset : public set
{
public:

    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        if (ps.size() == 3)
        {
            std::vector<std::vector<VERTEX_t>> walksvar = walks( ns->g, ns, ps[0]->v.iv, ps[1]->v.iv, ps[2]->v.iv );

            std::vector<valms> walksv {};
            for (auto w : walksvar)
            {
                std::vector<valms> res1 {};
                std::vector<valms> wv;
                valms v;
                v.t = mtdiscrete;
                for (auto u : w)
                {
                    v.v.iv = u;
                    res1.push_back(v);
                }
                valms walkv;
                walkv.t = mttuple;
                walkv.seti = make_setitr<setitr>(res1);
                walksv.push_back(walkv);
            }
            return make_setitr<setitr>(walksv);
        }
        std::cout << "Error in nWalksvset::takemeas\n";
        exit(1);
        return nullptr;
    }

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    nWalksvset( mrecords* recin ) : set(recin,"nWalksvs", "Set of n-length walks starting at first vertex and ending at second")
    {
        valms v1 {};
        v1.t = mtdiscrete;
        nps.add_parameter(v1.t, "n");
        valms v2 {};
        v2.t = mtdiscrete;
        nps.add_parameter(v2.t, "v1");
        valms v3 {};
        v3.t = mtdiscrete;
        nps.add_parameter(v3.t, "v2");
        bindnamedparams();
    }
    ~nWalksvset() {}

};


class Automset : public set
{
public:

    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        auto morphisms = enumisomorphisms(ns,ns);
        std::vector<valms> totalitylocal {};
        for (auto p : *morphisms) {
            std::vector<EDGE_t> tot {};
            tot.resize(p.size());
            for (auto i : p)
                tot[i.first] = i.second;
            valms v;
            v.t = mttuple;
            v.seti = make_setitr<setitrtuple<EDGE_t>>(tot);
            totalitylocal.push_back(v);
        }
        auto res = make_setitr<setitr>(totalitylocal);
        return res;
    }

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Automset( mrecords* recin ) : set(recin,"Automs", "Set of automorphism tuples") {}
    ~Automset()
    {
     //   if (res)
       //     for (auto v : res->totality)
         //       delete v.seti;
    }
};


class Stuple : public set
{
public:
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        auto initialsegmentmaker = getsubsegmentmaker(raw_ptr(ps[0]->seti));
        auto res = initialsegmentmaker->makesubsegment(0,ps[1]->v.iv);
        delete initialsegmentmaker;
        // claimsetitr(res);
        return res;
    }
    Stuple( mrecords* recin ) : set(recin,"Sp", "Tuple initial segment")
    {
        valms v;
        v.t = mttuple;
        nps.add_parameter(v.t, "tuple");
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "n");
        bindnamedparams();
    }

};

class Subtuple : public set
{
public:
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        auto s = raw_ptr(ps[0]->seti);
        auto start = ps[1]->v.iv;
        auto stop = ps[2]->v.iv;
        auto subsegmentmaker = getsubsegmentmaker(s);
        auto res = subsegmentmaker->makesubsegment(start, stop);
        delete subsegmentmaker;
        return res;
    }
    Subtuple( mrecords* recin ) : set(recin,"Subp", "Tuple subsequence")
    {
        valms v;
        v.t = mttuple;
        nps.add_parameter(v.t, "tuple");
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "m");
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "n");
        bindnamedparams();
    }

};

class Reversetuple : public set
{
public:
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        auto s = raw_ptr(ps[0]->seti);
        auto reversemaker = getreversemaker(s);
        auto res = reversemaker->makereverse();
        delete reversemaker;
        return res;
    }
    Reversetuple( mrecords* recin ) : set(recin,"Reversep", "Reverse tuple")
    {
        valms v;
        v.t = mttuple;
        nps.add_parameter(v.t, "tuple");
        bindnamedparams();
    }

};

class Tallytuple : public set
{
    public:
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        auto p = ps[0]->seti->getitrpos(false);
        auto s = ps[1]->v.iv;
        if (s < 0)
        {
            while  (!p.ended())
            {
                auto next = p.getnext().v.iv;
                s = next > s ? next : s;
            }
        }
        if (s < 0)
        {
            std::cerr << "Tallyp called with negative size\n";
            s = 0;
        }
        std::vector<LONGINT> totality;
        totality.resize(s);
        for (auto i = 0; i < s; ++i)
        {
            totality[i] = 0;
        }
        p.reset();
        while (!p.ended())
        {
            auto next = p.getnext().v.iv;
            totality[next]++;
        }
        // delete p;
        auto out = make_setitr<setitrtuple<LONGINT>>(totality);
        return out;
    }
    Tallytuple( mrecords* recin ) : set(recin,"Tallyp", "counts index's number of occurrences in the input setd or tuple")
    {
        valms v;
        v.t = mttuple;
        nps.add_parameter(v.t, "tuple");
        valms v2;
        v2.t = mtdiscrete;
        nps.add_parameter(v2.t, "size");
        bindnamedparams();
    }
};

class Flattentuple : public set
{
public:
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        auto p = ps[0]->seti->getitrpos(false);
        auto copies = ps[1]->v.bv;
        std::vector<LONGINT> totality {};
        int i = 0;
        while (!p.ended())
        {
            auto next = p.getnext().v.iv;
            if (next > 0)
            {
                totality.push_back(i);
                for (int n = 1; n < next && copies; ++n)
                {
                    totality.push_back(i);
                }
            }
            ++i;
        }
        // delete p;
        auto out = make_setitr<setitrtuple<LONGINT>>(totality);
        return out;
    }
    Flattentuple( mrecords* recin ) : set(recin,"Flattenp", "fills pos n with copies of the nth non-zero value in the input tuple")
    {
        valms v;
        v.t = mttuple;
        nps.add_parameter(v.t, "tuple");
        valms v2;
        v2.t = mtbool;
        nps.add_parameter(v2.t, "copies?");
        bindnamedparams();
    }
};



class nEset : public set
{
public:
    // graphtype* ginv;


    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        const auto* g = ns->g;
        const size_t dim = static_cast<size_t>(g->dim);
        auto itr = make_setitr<setitr2dwrapper>(g->dim);

        if (dim == 0) {
            return itr;
        }

        const size_t src_wpr = g->am->view.words_per_row;
        const size_t dst_wpr = (dim + 63) / 64;
        const uint64_t* __restrict src = g->am->view.data;
        uint64_t* __restrict dst = itr->data();

        const unsigned rem = dim & 63;
        const uint64_t last_word_mask = (rem == 0) ? ~0ULL : ((1ULL << rem) - 1);
        const size_t valid_wpr = std::min(src_wpr, dst_wpr);

        // Rows 0 .. dim - 2: zero lower triangle [0, u], invert upper triangle [u + 1, dim - 1]
        for (size_t u = 0; u + 1 < dim; ++u) {
            const uint64_t* __restrict srow = src + u * src_wpr;
            uint64_t* __restrict drow = dst + u * dst_wpr;

            const size_t start_col  = u + 1;
            const size_t start_word = start_col >> 6;
            const unsigned start_bit = start_col & 63;
            const uint64_t upper_mask = ~0ULL << start_bit; // Clears diagonal (u, u) and all bits < u

            // 1. Zero words strictly in the lower triangle without reading `srow`
            for (size_t w = 0; w < start_word; ++w) {
                drow[w] = 0ULL;
            }

            // 2. Invert upper-triangle words
            for (size_t w = start_word; w < valid_wpr; ++w) {
                uint64_t word = ~srow[w];
                if (w == start_word) {
                    word &= upper_mask;
                }
                if (w + 1 == dst_wpr) {
                    word &= last_word_mask;
                }
                drow[w] = word;
            }

            // 3. Zero any remaining words if dst_wpr > src_wpr
            for (size_t w = valid_wpr; w < dst_wpr; ++w) {
                drow[w] = 0ULL;
            }
        }

        // Final row (u = dim - 1) has no upper-triangle neighbors -> all zeros
        std::fill_n(dst + (dim - 1) * dst_wpr, dst_wpr, 0ULL);

        itr->invalidate();
        return itr;
    }



/*
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        auto g = ns->g;
        auto ginv = new graphtype(g->dim);
        graphcomplement(g, ginv);

        const VERTEX_t dim = g->dim;
        const size_t nw = g->am->view.words_per_row * dim;

        auto itr = make_setitr<setitr2dwrapper>( g->dim);
        if (nw > 0) {
            std::memcpy(itr->data(), ginv->am->view.data, nw * sizeof(uint64_t));
        }
        delete ginv;
        return itr;
    }
*/
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    nEset( mrecords* recin ) : set(recin,"nE", "Graph non-edges set") {}

    ~nEset()
    {
        // delete ginv;
    }

};

class Sizedsubset : public set
{
public:
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        if (ps.size() == 2)
        {
            VERTEX_t size = ps[1]->v.iv;
            auto setA = raw_ptr(ps[0]->seti);
            // f[idx] = new setitrsizedsubset(setA,size );
            // if (setA == f)
                // std::cout << "Circular reference in Sizedsubset\n";
            // return f[idx];
            auto f = make_setitr<setitrsizedsubset>(setA,size);
            return f;
        }
        std::cout << "Error in Sizedsubset::takemeas\n";
        return nullptr;
    }

    Sizedsubset( mrecords* recin ) : set(recin,"Sizedsubset", "Sized subset")
    {
        valms v;
        v.t = mtset;
        nps.add_parameter(v.t, "set");
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "size");
        bindnamedparams();
    }
    ~Sizedsubset()
    {
//        delete f;
    }
};


class Setpartitionset : public set
{
public:
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        return make_setitr<setitrpartition>(raw_ptr(ps[0]->seti));
    }

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Setpartitionset( mrecords* recin ) : set(recin,"Setpartition", "Set partitions")
    {
        valms v;
        v.t = mtset;
        nps.add_parameter(v.t, "set");
        bindnamedparams();
    }
    ~Setpartitionset() {}
};


class Setnpartitionset : public set
{
public:
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        if (ps.size() == 2)
        {
            return make_setitr<setitrkpartition>(raw_ptr(ps[0]->seti),ps[1]->v.iv);
        }
        std::cerr << "Error in Setnpartitionset::takemeas\n";
        return nullptr;
    }

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Setnpartitionset( mrecords* recin ) : set(recin,"Setnpartitions", "Partition set into n partitions")
    {
        valms v;
        v.t = mtset;
        nps.add_parameter(v.t, "set");
        valms v2;
        v2.t = mtdiscrete;
        nps.add_parameter(v2.t, "size");
        bindnamedparams();
    }
    ~Setnpartitionset() {}
};



class NNset : public set
{
public:
    // std::vector<std::shared_ptr<setitrint>> f {};
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
//        delete f;
        if (ps.size() == 1)
        {
            // if (f.size() <= idx)
                // f.resize(idx+1);
            LONGINT size = ps[0]->v.iv;
            // f[idx] = new setitrint(size-1);
            // return f[idx];
            SETITR_ptr f;
            if (size > 0)
                f = make_setitr<setitrint>(size,true);
            else
                f = make_setitr<setitrint>(0);
            return f;
        }
        std::cout << "Error in NNset::takemeas\n";
        return nullptr;
    }

    NNset( mrecords* recin ) : set(recin,"NN", "Natural numbers finite set")
    {
        valms v;
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "n");
        bindnamedparams();
    }
};

class Nullset : public set
{
    public:
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx) override
    {
        return make_setitr<setitrint>(0);
    }

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        return make_setitr<setitrint>(0);
    }

    Nullset( mrecords* recin ) : set(recin,"Nulls", "Null (empty) set") {}
    ~Nullset() {
        // delete itr;
    }
};

class SubgraphsonUset : public set {
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        // to do (not yet incorporated into factory
        return make_setitr<setitrint>(0);
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    SubgraphsonUset( mrecords* recin ) : set(recin, "SubgraphsonU", "Subgraphs on a vertex set U set") {
        valms v;
        v.t = mtset;
        nps.add_parameter(v.t, "U");
        bindnamedparams();
    }


};

class SubgraphsonDset : public set {
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        // to do
        return make_setitr<setitrint>(0);
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    SubgraphsonDset( mrecords* recin ) : set(recin, "SubgraphsonD", "Subgraphs on an edge set D set") {
        valms v;
        v.t = mtset;
        nps.add_parameter(v.t, "U");
        bindnamedparams();
    }
};


class Subgraphsset: public set
{
    public:
    Subgraphsset( mrecords* recin ) : set(recin, "Subgraphs", "set of subgraphs") {}
};

class InducedSubgraphsset: public set
{ // Diestel p. 4
public:
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        // un-implemented
        return make_setitr<setitrint>(0);
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    InducedSubgraphsset( mrecords* recin ) : set(recin, "InducedSubgraphss", "set of induced subgraphs") {}
};

inline void extendverticestocomponent( graphtype* g, neighborstype* ns, bool* vertices )
{
    const int dim = g->dim;
    bool changed = true;
    auto donevertices = new bool[dim];
    memset(donevertices,0,sizeof(bool)*dim);
    while (changed)
    {
        changed = false;
        for (VERTEX_t i=0; i < dim; ++i)
        {
            if (vertices[i] && !donevertices[i]) {
                for (VERTEX_t j = 0; j < ns->degrees[i]; ++j )
                {
                    const VERTEX_t v = ns->neighborslist[i*dim + j];
                    changed = changed || !vertices[v];
                    vertices[v] = true;
                }
                donevertices[i] = true;
            }
        }
    }
    delete[] donevertices;
}

inline void extendverticestocomponent_bitpacked( graphtype* g, neighborstype* ns, abstractsetitrint& itrint )
{
    const int dim = g->dim;
    bool changed = true;
    auto donevertices = new bool[dim];
    memset(donevertices,0,sizeof(bool)*dim);
    while (changed)
    {
        changed = false;
        for (VERTEX_t i=0; i < dim; ++i)
        {
            if (itrint.test(i) && !donevertices[i]) {
                for (VERTEX_t j = 0; j < ns->degrees[i]; ++j )
                {
                    const VERTEX_t v = ns->neighborslist[i*dim + j];
                    changed = changed || !itrint.test(v);
                    itrint.set(v);
                }
                donevertices[i] = true;
            }
        }
    }
    delete[] donevertices;
}





class Componentsset : public set
// Diestel p 12
{
public:
    SETITR_ptr takemeas( neighborstype* ns, const params& ps ) override
    {
        auto g = ns->g;
        std::vector<valms> tot {};
        if (g->dim == 0) return make_setitr<setitr>(tot);
        auto verticesset = make_setitr<setitrint>(g->dim);
        const VERTEX_t dim = g->dim;
        bool* vertices = static_cast<bool*>(malloc(dim * sizeof(bool)));
        memset(vertices,0,sizeof(bool)*dim);
        for (VERTEX_t i = 0; i < dim; )
        {
            auto itr = verticesset->getitrpos(true);
            auto component = make_setitr<setitrsubset>(verticesset);
            std::fill_n(component->mutable_words(), component->num_words, uint64_t{0});
            component->set(i);
            extendverticestocomponent_bitpacked(g,ns,*component);

            for (VERTEX_t j = 0; j < dim; ++j)
                vertices[j] = vertices[j] || component->test(j);
            valms v;
            component->invalidate();
            v.t = mtset;
            component->reset();
            v.seti = std::move(component);
            tot.push_back(v);
            ++i;
            while (vertices[i] && i < dim)
                ++i;
            // // delete itr; since it seg faults
        }
        free(vertices);
        return make_setitr<setitr>(tot);
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Componentsset( mrecords* recin ) : set(recin, "Componentss", "set of graph components") {}
};


inline neighborstype* pathsubgraphaddedges( graphtype* gout, std::vector<VERTEX_t> vv) {
    const size_t dim = static_cast<size_t>(gout->dim);
    const size_t wpr = gout->am->view.words_per_row;

    // 1. Zero the bit-packed buffer (`dim * words_per_row` 64-bit words)
    if (dim > 0 && gout->am->view.data) {
        std::fill_n(gout->am->view.data, dim * wpr, 0ULL);
    }
    for (VERTEX_t i = 0; i+1 < dim; ++i)
    {
        gout->am->view.set_edge(i,i+1);
    }
    return new neighborstype(gout);
}

inline void inducedsubgraphedges( graphtype& g, std::vector<VERTEX_t> vv, const graphtype* gout) {
    auto dim = gout->dim;
    auto dimg = g.dim;
    if (dim == 0)
        return;
    const size_t wpr = gout->am->view.words_per_row;

    // 1. Zero the bit-packed buffer (`dim * words_per_row` 64-bit words)
    if (dim > 0 && gout->am->view.data) {
        std::fill_n(gout->am->view.data, dim * wpr, 0ULL);
    }
    for (VERTEX_t i = 0; i+1 < dim; ++i)
        for (VERTEX_t j = i+1; j < dim; ++j)
        {
            gout->am->view.write_edge(i,j,g.am->view.get_edge(vv[i],vv[j]));
        }
}

inline void inducedsubgraphvertices( const graphtype& g, const std::vector<valms>& vv,
    std::vector<VERTEX_t>& vout, graphtype* gout ) {

    VERTEX_t dimg = g.dim;
    VERTEX_t dim = vv.size();
    if (dim >= 1)
    {
        auto vmap = static_cast<VERTEX_t*>(malloc(dim * sizeof(VERTEX_t)));
        VERTEX_t i = 0;
        bool labelled = g.vertexlabels.size() == dimg;
        if (labelled)
            gout->vertexlabels.resize(dim);
        for (auto v : vv)
        {
            if (v.t == mtstring && labelled)
            {
                for (int k = 0; k < dimg; ++k)
                    if (g.vertexlabels[k] == *v.v.rv)
                    {
                        vmap[i] = k;
                        gout->vertexlabels[i] = *v.v.rv;
                        break;
                    }
            } else
            {
                LONGINT vidx;
                mtconverttodiscrete(v,vidx);
                vmap[i] = vidx;
                if (labelled)
                    gout->vertexlabels[i] = g.vertexlabels[vidx];
            }
            ++i;
        }
        vout.clear();
        for (VERTEX_t i = 0; i < dim; ++i)
            vout.push_back(vmap[i]);
        free(vmap);
    } else {
        vout.clear();
    }
}

inline void subgraphvertices( const graphtype& g, const std::vector<valms>& vv,
    std::vector<VERTEX_t>& vout, graphtype* gout ) {

    VERTEX_t dimg = g.dim;
    VERTEX_t dim = vv.size();
    if (dim >= 1)
    {
        auto vmap = static_cast<VERTEX_t*>(malloc(dim * sizeof(VERTEX_t)));
        VERTEX_t i = 0;
        bool labelled = g.vertexlabels.size() == dimg;
        if (labelled)
            gout->vertexlabels.resize(dim);
        for (auto v : vv)
        {
            if (v.t == mtstring && labelled)
            {
                for (int k = 0; k < dimg; ++k)
                    if (g.vertexlabels[k] == *v.v.rv)
                    {
                        vmap[i] = k;
                        gout->vertexlabels[i] = *v.v.rv;
                        break;
                    }
            } else
            {
                LONGINT vidx;
                mtconverttodiscrete(v,vidx);
                vmap[i] = vidx;
                if (labelled)
                    gout->vertexlabels[i] = g.vertexlabels[vidx];
            }
            ++i;
        }
        vout.clear();
        for (VERTEX_t i = 0; i < dim; ++i)
            vout.push_back(vmap[i]);
        free( vmap );
    } else {
        vout.clear();
    }
}

inline void subgraphedges( const graphtype& g, const std::vector<VERTEX_t>& vmap, std::vector<std::pair<VERTEX_t,VERTEX_t>>& eout, const graphtype* gout) {
    auto dim = gout->dim;
    auto dimg = g.dim;
    const size_t wpr = gout->am->view.words_per_row;

    // 1. Zero the bit-packed buffer (`dim * words_per_row` 64-bit words)
    if (dim > 0 && gout->am->view.data) {
        std::fill_n(gout->am->view.data, dim * wpr, 0ULL);
    }
    std::vector<VERTEX_t> vinv;
    vinv.resize(dimg);
    for (VERTEX_t i = 0; i < vmap.size(); ++i)
        vinv[vmap[i]] = i;
    for (int k = 0; k < eout.size(); ++k)
    {
        gout->am->view.set_edge(vinv[eout[k].first],vinv[eout[k].second]);
        // gout->am[vinv[eout[k].first]*dim + vinv[eout[k].second]] = true; // g.adjacencymatrix[eout[k].first*dim + eout[k].second];
        // gout->am[vinv[eout[k].second]*dim + vinv[eout[k].first]] = true; // g.adjacencymatrix[eout[k].second*dim + eout[k].first];
    }

}



class Edgesset : public set {
public:
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override {
        VERTEX_t dim = ns->g->dim;
        auto gtemp = new graphtype(dim);
        copygraph(ns->g,gtemp);
        auto itr = ps[0]->seti->getitrpos(false);
        bool* negvertices = new bool[dim];
        // memset(negvertices,true,sizeof(bool)*dim);
        for (VERTEX_t i = 0; i < dim; ++i)
            negvertices[i] = true;
        while (!itr.ended()) {
            auto v = itr.getnext().v.iv;
            negvertices[v] = false;
        }
        for (VERTEX_t i = 0; i < dim; ++i) {
            if (negvertices[i]) {
                for (auto j = 0; j < dim; ++j) {
                    gtemp->am->view.clear_edge(i,j);
                    // gtemp->am[j*dim+i] = false;
                }
            }
        }
        // delete itr;
        auto out = make_setitr<setitr2dwrapper>( *gtemp->am->view.data );
        // auto out = new setitredges(gtemp);
        return out;
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Edgesset( mrecords* recin ) : set(recin, "Edgess", "Edges associated with the given set of vertices") {
        valms v;
        v.t = mtset;
        nps.add_parameter(v.t, "U");
        bindnamedparams();
    }
};


class Gpathsset : public set
{
public:
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        auto g = ns->g;
        std::vector<std::vector<VERTEX_t>> out;
        pathsbetweentuples(g,ns,ps[0]->v.iv,ps[1]->v.iv, out);

        std::vector<valms> temp {};
        for (auto p : out) {

            std::vector<valms> vv {};
            for (auto v : p) {
                valms u;
                u.t = mtdiscrete;
                u.v.iv = v;
                vv.push_back(u);
            }

            auto pathg = new graphtype(p.size());
            std::vector<VERTEX_t> vout;
            inducedsubgraphvertices(*g,vv,vout, pathg);
            pathsubgraphaddedges(pathg,p);

            auto pathns = new neighborstype(pathg);
            valms u;
            u.t = mtgraph;
            u.v.nsv = pathns;
            temp.push_back(u);
        }
        return make_setitr<setitr>(temp);
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Gpathsset( mrecords* recin ) : set(recin,"Gpathss", "Graphs of paths between two vertices")
    {
        valms v;
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "v1");
        nps.add_parameter(v.t, "v2");
        bindnamedparams();
    }
};





class TupletoSet : public set
{
    setitr* itr {};
    public:
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        if (auto s = dynamic_cast<setitrtuple<LONGINT>*>(raw_ptr(ps[0]->seti)))
        {
            if (!s->computed)
                s->compute();
            size_t maxelt = INT_MAX;
            for (EDGE_t i = 0; i < s->length; ++i)
                maxelt = (maxelt == INT_MAX || maxelt < s->elts[i]) ? s->elts[i] : maxelt;

            auto res = make_setitr<setitrint>(maxelt+1);
            for (auto i = 0; i < s->length; ++i)
                res->set(s->elts[i]);
            res->invalidate();
            res->reset();
            return res;
        } else // ... add support for boolean and continuous tuples
            if (auto* sraw = dynamic_cast<setitrtuple<double>*>(raw_ptr(ps[0]->seti)))
            {
                if (!s->computed)
                    s->compute();
                std::vector<const valms*> totality {};
                auto r = s->getitrpos(false);
                while (!r.ended())
                {
                    totality.push_back(&r.getnext());
                }
                auto res = make_setitr<setitr>(totality);
                // delete r;
                return res;
            }

        if (ps[0]->t == mtset || ps[0]->t == mttuple)
            return ps[0]->seti->clone();
        std::cerr << "Error in TupletoSet::takemeas: dynamic cast error, wrong type passed\n";
        exit(1);

    }

    TupletoSet( mrecords* recin ) : set(recin, "TupletoSet", "Converts a tuple to a set")
    {
        valms v {};
        v.t = mttuple;
        nps.add_parameter(v.t, "tuple");
        bindnamedparams();
    }
};



class Pathsset : public set
{
public:

    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        std::cerr << "Not supported\n";
        return nullptr;
    }


    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        auto g = ns->g;
        // valms& v = rec->alloc_valms(idx,mtset);
        // v.seti = make_setitr<setitrpaths>(g,ns,ps[0]->v.iv,ps[1]->v.iv);
        // return v.seti;
        return make_setitr<setitrpaths>(g,ns,ps[0]->v.iv,ps[1]->v.iv);

    }

    Pathsset( mrecords* recin ) : set(recin,"Pathss", "Paths between two vertices set (ordered)")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "v1");
        nps.add_parameter(v.t, "v2");
        bindnamedparams();
    }
};

/* Obsolete because it is much slower than Shortpathp
class Pathtuple : public set
{
public:

    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        auto g = ns->g;
        std::vector<vertextype> path {};
        pathbetweentuple(g,ns,ps[0]->v.iv,ps[1]->v.iv,path);
        return new setitrtuple<int>(path);
    }


    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Pathtuple( mrecords* recin ) : set(recin,"Pathp", "Fast find one path between two vertices tuple")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.push_back(std::pair{"v1",v});
        nps.push_back(std::pair{"v2",v});
        bindnamedparams();
    }
};
*/

class Pathtuple : public set
{
public:

    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        auto g = ns->g;
        std::vector<VERTEX_t> path {};
        shortpathbetweentuple(g,ns,ps[0]->v.iv,ps[1]->v.iv,path);
        return make_setitr<setitrtuple<VERTEX_t>>(path);
    }


    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Pathtuple( mrecords* recin ) : set(recin,"Pathp", "One path between two vertices of shortest length tuple")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "v1");
        nps.add_parameter(v.t, "v2");
        bindnamedparams();
    }
};


class Pathsusingvsetset : public set
{
public:

    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        itrpos vsitr = ps[2]->seti->getitrpos(false);
        std::vector<VERTEX_t> vs {};
        vs.push_back(ps[0]->v.iv);
        vs.push_back(ps[1]->v.iv);
        while (!vsitr.ended())
            vs.push_back(vsitr.getnext().v.iv);
        auto subns = new neighborstype(findedgesgivenvertexset(ns->g,vs));

        // delete vsitr;
        auto res = make_setitr<setitrpaths>(subns->g,subns,ps[0]->v.iv,ps[1]->v.iv);
        return res;
    }


    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Pathsusingvsetset( mrecords* recin ) : set(recin,"Pathsusingvsets", "Paths between two vertices using only vertices in set")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "v1");
        nps.add_parameter(v.t, "v2");
        v.t = mtset;
        nps.add_parameter(v.t, "vs");
        bindnamedparams();
    }
};

class Pathsusingesetset : public set
{
public:

    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        itrpos esitr = ps[2]->seti->getitrpos(false);
        std::vector<std::pair<VERTEX_t,VERTEX_t>> es {};
        while (!esitr.ended())
        {
            itrpos eitr = esitr.getnext().seti->getitrpos(false);
            es.emplace_back(eitr.getnext().v.iv,eitr.getnext().v.iv);
            // delete eitr;
        }
        auto subns = new neighborstype(findedgesgivenedgeset(ns->g,es));

        // delete esitr;
        auto res = make_setitr<setitrpaths>(subns->g,subns,ps[0]->v.iv,ps[1]->v.iv);
        return res;
    }


    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Pathsusingesetset( mrecords* recin ) : set(recin,"Pathsusingesets", "Paths between two vertices using only edges in set")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "v1");
        nps.add_parameter(v.t, "v2");
        v.t = mtset;
        nps.add_parameter(v.t, "es");
        bindnamedparams();
    }
};


class Epathsset : public set
{
public:

    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        auto g = ns->g;
        std::vector<std::vector<VERTEX_t>> vpath {};
        pathsbetweentuples(g,ns,ps[0]->v.iv,ps[1]->v.iv, vpath);
        std::vector<valms> res {};
        for (auto path : vpath)
        {
            std::vector<valms> epath {};
            for (VERTEX_t i = 0; i < path.size()-1; ++i)
            {
                valms v;
                v.t = mtset;
                if (path[i] <path[i+1])
                    v.seti = make_setitr<setitrintpair>( path[i], path[i+1]);
                else
                    v.seti = make_setitr<setitrintpair>( path[i+1], path[i]);
                epath.push_back(v);
            }
            valms u;
            u.t = mtset;
            u.seti = make_setitr<setitr>(epath);
            res.push_back(u);
        }

        return make_setitr<setitr>(res);
    }


    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Epathsset( mrecords* recin ) : set(recin,"Epathss", "Edge paths between two vertices")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "v1");
        nps.add_parameter(v.t, "v2");
        bindnamedparams();
    }
};


class Cyclesvset : public set
{
public:
    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        auto res = make_setitr<setitrcyclesv>(ns->g,ns,ps[0]->v.iv);
        return res;
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Cyclesvset( mrecords* recin ) : set(recin,"Cyclesvs", "Cycles from a vertex")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "v");
        bindnamedparams();
    }

};

class Cyclesset : public set
{
public:

    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        auto res = make_setitr<setitrcycles>(ns->g,ns);
        return res;
    }

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Cyclesset( mrecords* recin ) : set(recin,"Cycless", "All cycles") {}

};


class nCyclesset : public set
{ // not yet included, as it is not done
public:

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        auto g = (*rec->gptrs)[idx];
        neighborstype* ns = (*rec->nsptrs)[idx];
        auto res = make_setitr<setitrcycles>(g,ns);
        return res;
    }

    nCyclesset( mrecords* recin ) : set(recin,"nCycless", "All cycles of length n") {}

};


class aset : public set {
public:
    aset( mrecords* recin ) : set( recin, "as", "set of vertices adjacent to given vertex")
    {
        valms p1 {};
        p1.t = mtdiscrete;
        nps.add_parameter(p1.t, "v");
        bindnamedparams();
    }
    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        VERTEX_t v;
        v = ps[0]->v.iv;
        auto row = make_setitr<setitrint>(g->dim);
        std::fill_n(row->data(), row->num_words, uint64_t{0});
        for (VERTEX_t i = 0; i < g->dim; ++i)
            if (g->am->view.get_edge(v,i))
                row->set(i);
        row->invalidate();
        row->reset();
        return row;
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};



class eadjset : public set {
public:
    eadjset( mrecords* recin ) : set( recin, "eadjs", "set of edges adjacent to given vertex")
    {
        valms p1 {};
        p1.t = mtdiscrete;
        nps.add_parameter(p1.t, "v");
        bindnamedparams();
    }
    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        VERTEX_t v;
        v = ps[0]->v.iv;

        std::vector<valms> res {};
        for (VERTEX_t i = 0; i < v; i++)
            if (g->am->view.get_edge(v,i))
            {
                valms r;
                r.t = mtset;
                r.seti = make_setitr<setitrintpair>( i, v);
                res.push_back(r);
            }
        for (VERTEX_t i = v+1; i < g->dim; i++)
            if (g->am->view.get_edge(v,i))
            {
                valms r;
                r.t = mtset;
                r.seti = make_setitr<setitrintpair>( v, i);
                res.push_back(r);
            }

        return make_setitr<setitr>(res);
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class e2eadjset : public set {
public:
    e2eadjset( mrecords* recin ) : set( recin, "e2eadjs", "set of edges adjacent to given edge")
    {
        nps.add_parameter(mtset,"e");
        bindnamedparams();
    }
    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        auto e = ps[0]->seti->getitrpos(false);
        auto e1 = e.getnext();
        auto e2 = e.getnext();
        // delete e;
        auto v1 = e1.v.iv;
        auto v2 = e2.v.iv;

        std::vector<valms> res {};

        VERTEX_t v = EMPTY_VERTEX;
        VERTEX_t u;
        while (true)
        {
            if (v == EMPTY_VERTEX)
            {
                v = v1;
                u = v2;
            }
            else if (v == v1)
            {
                v = v2;
                u = v1;
            } else break;
            for (VERTEX_t i = 0; i < v; i++)
            {
                if (i == u)
                    continue;
                if (g->am->view.get_edge(v,i))
                {
                    valms r;
                    r.t = mtset;
                    r.seti = make_setitr<setitrintpair>( i, v);
                    res.push_back(r);
                }
            }
            for (VERTEX_t i = v+1; i < g->dim; i++)
            {
                if (i == u)
                    continue;
                if (g->am->view.get_edge(v,i))
                {
                    valms r;
                    r.t = mtset;
                    r.seti = make_setitr<setitrintpair>( v, i);
                    res.push_back(r);
                }
            }
        }

        return make_setitr<setitr>(res);
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};





class Nset : public set {
    // Diestel p. ??
public:

    Nset( mrecords* recin ) : set( recin, "Ns", "Set of neighbors of a vertex set")
    {
        valms p1;
        p1.t = mtset;
        nps.add_parameter(p1.t, "set");
        bindnamedparams();
    }
    SETITR_ptr takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
//        if (ps.size() == 1) {
            auto s = ps[0]->seti->getitrpos(false);
            // if (std::shared_ptr<setitrint> s = dynamic_cast<std::shared_ptr<setitrint>>(ps[0]->seti))
            // {
            auto S = static_cast<bool*>(malloc(g->dim * sizeof(bool)));
            memset(S,false,g->dim*sizeof(bool));
            while (!s.ended())
            {
                auto v = s.getnext();
                S[v.v.iv] = true;
            }
            auto N = static_cast<bool*>(malloc(g->dim * sizeof(bool)));
            memset(N,false,g->dim * sizeof(bool));
            VERTEX_t cnt = 0;
            std::vector<valms> nbrs {};
            for (VERTEX_t i = 0; i < g->dim; ++i)
                if (S[i])
                    for (VERTEX_t j = 0; j < ns->degrees[i]; ++j)
                    {
                        VERTEX_t nbr = ns->neighborslist[i*g->dim + j];
                        if (!N[nbr] && !S[nbr])
                        {
                            valms v;
                            v.t = mtdiscrete;
                            v.v.iv = nbr;
                            nbrs.push_back(v);
                            cnt++;
                        }
                        N[nbr] = true;
                    }
            free(N);
            free(S);
            // delete s;
            valms res;
            return make_setitr<setitr>(nbrs);
            // }
//        }
//        std::cout << "Wrong number of parameters or parameter types passed to Nset\n";
//        return 0;
    }
    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns, ps);
    }
};

class Chituple : public set
{
public:
    Chituple( mrecords* recin ) : set( recin, "Chip", "Coloring of a graph using back-tracking algorithm") {}
    SETITR_ptr takemeas( neighborstype* ns, const params& ps) override
    {
        //        if (ps.size() != 0)
        //        {
        //            std::cout << "Wrong number of parameters to Chip\n";
        //        }
        graphtype* g = ns->g;
        std::vector<std::vector<VERTEX_t> > graph = convertadjacencymatrix(ns);
        VERTEX_t c =  g->dim == 0 ? 0 : 1;
        while (c < g->dim && !graphColoring(graph,c))
            ++c;
        auto color = graphColoringtuple(convertadjacencymatrix(ns), c);
        std::vector<VERTEX_t> tot;
        tot.resize(color.size());
        int i = 0;
        for (auto c : color )
        {
            //            valms v;
            //            v.t = mtdiscrete;
            //            v.v.iv = c;
            tot[i++] = c;
        }
        auto res = make_setitr<setitrtuple<VERTEX_t>>(tot);
        return res;
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class Chigreedytuple : public set
{
public:
    Chigreedytuple( mrecords* recin ) : set( recin, "Chigreedyp", "Coloring of a graph using greedy algorithm") {}
    SETITR_ptr takemeas( neighborstype* ns, const params& ps) override
    {
        //        if (ps.size() != 0)
        //        {
        //            std::cout << "Wrong number of parameters to Chigreedyp\n";
        //        }
        graphtype* g = ns->g;
        auto color = greedyColoringtuple(convertadjacencymatrix(ns));
        std::vector<VERTEX_t> tot;
        tot.resize(color.size());
        VERTEX_t i = 0;
        for (auto c : color )
        {
            // valms v;
            // v.t = mtdiscrete;
            // v.v.iv = c;
            tot[i++] = c;
        }
        auto res = make_setitr<setitrtuple<VERTEX_t>>(tot);
        return res;
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class nwalksbetweentuple : public set
{
public:
    nwalksbetweentuple( mrecords* recin ) :
        set( recin, "nwalksbetweenp", "Matrix of walk counts of given length between each vertex pair")
    {
        nps.add_parameter(mtdiscrete,"walk length");
        bindnamedparams();
    };
    SETITR_ptr takemeas( neighborstype* ns, const params& ps) override
    {
        VERTEX_t dim = ns->g->dim;
        // int in1[dim*dim];
        // int in2[dim*dim];
        // out = new VERTEX_t[dim*dim];
        auto in1 = static_cast<VERTEX_t*>(malloc(dim * dim * sizeof(VERTEX_t)));
        auto in2 = static_cast<VERTEX_t*>(malloc(dim * dim * sizeof(VERTEX_t)));
        auto out = static_cast<VERTEX_t*>(malloc(dim * dim * sizeof(VERTEX_t)));

        std::shared_ptr<VERTEX_t> blockOwner(out,&std::free);

        memset(in1,0,sizeof(VERTEX_t) * dim * dim);
        for (VERTEX_t i = 0; i < dim; ++i)
            in1[i*dim+i] = 1;
        for (VERTEX_t i = 0; i < dim; i++)
            for (VERTEX_t j = 0; j < dim; j++)
                in2[i*dim + j] = ns->g->am->view.get_edge(i,j);
        memcpy (out,in1,dim*dim*sizeof(VERTEX_t));
        for (VERTEX_t i = 0; i < ps[0]->v.iv; i++)
        {
            squarematrixmultiply(out,in1,in2,dim);
            memcpy(in1,out,dim * dim * sizeof(VERTEX_t));
        }

        std::vector<setitrtuple<VERTEX_t>*> tuples {};
        tuples.resize(dim);
        for (VERTEX_t i = 0; i < dim; ++i)
        {
            auto slice = std::make_unique<VERTEX_t[]>(dim);
            tuples[i] = make_setitr<setitrtuple<VERTEX_t>>(dim,std::move(slice));
            // tuples[i] = new setitrtuple<VERTEX_t>(dim,&out[i*dim]);
        }
        blockOwner.reset();
        auto res = make_setitr<setitrtuple2d<VERTEX_t>>(tuples);
        free(in1);
        free(in2);
        free(out);

        return res;
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class nwalksbetweenfasttuple : public set
{
public:
    nwalksbetweenfasttuple( mrecords* recin ) :
        set( recin, "nwalksbetweenfastp", "Fast (1D) Array of walk counts of given length between each vertex pair")
    // this was added 12/15/2025 to preserve the fast ability but also to code by default a tuple of tuples response
    {
        nps.add_parameter(mtdiscrete,"walk length");
        bindnamedparams();
    };
    SETITR_ptr takemeas( neighborstype* ns, const params& ps) override
    {
        VERTEX_t dim = ns->g->dim;
        // int in1[dim*dim];
        // int in2[dim*dim];
        // out = new VERTEX_t[dim*dim];

        auto in1 = static_cast<VERTEX_t*>(malloc(dim * dim * sizeof(VERTEX_t)));
        auto in2 = static_cast<VERTEX_t*>(malloc(dim * dim * sizeof(VERTEX_t)));
        auto out = static_cast<VERTEX_t*>(malloc(dim * dim * sizeof(VERTEX_t)));

        memset(in1,0,sizeof(VERTEX_t) * dim * dim);
        for (VERTEX_t i = 0; i < dim; ++i)
            in1[i*dim+i] = 1;
        for (VERTEX_t i = 0; i < dim; i++)
            for (VERTEX_t j = 0; j < dim; ++j)
                in2[i*dim + j] = ns->g->am->view.get_edge(i,j);
        memcpy (out,in1,dim*dim*sizeof(VERTEX_t));
        for (VERTEX_t i = 0; i < ps[0]->v.iv; i++)
        {
            squarematrixmultiply(out,in1,in2,dim);
            memcpy(in1,out,dim * dim * sizeof(VERTEX_t));
        }
        std::free (in1);
        std::free (in2);
        return make_setitr<setitrtuple<VERTEX_t>>(dim*dim,out); // setitrtuple will free out
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};


class Connvtuple : public set
{
public:
    Connvtuple( mrecords* recin ) : set( recin, "Connv", "Matrix of connectedness") {}
    SETITR_ptr takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        const VERTEX_t dim = g->dim;
        auto out = new BOOL_t[dim*dim];
        verticesconnectedmatrix( out, g, ns );
        std::vector<setitrtuple<BOOL_t>*> tuples {};
        tuples.resize(dim);
        for (VERTEX_t i = 0; i < dim; ++i)
            tuples[i] = make_setitr<setitrtuple<BOOL_t>>(dim,&out[i*dim]);
        auto res = make_setitr<setitrtuple2d<BOOL_t>>(tuples);
        return res;
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};


class Connmatrix : public set
{ // this is apparently duplicate of Connv, and this implementation is 25% faster on one test run
public:
    Connmatrix( mrecords* recin ) :
        set( recin, "Connmatrix", "Matrix of vertex connectedness") {};
    SETITR_ptr takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        const VERTEX_t dim = g->dim;

        std::vector<BOOL_t*> outv;
        connectedpartition(g,ns,outv);

        std::vector<setitrtuple<BOOL_t>*> tuples;
        std::vector<BOOL_t*> matrix;
        matrix.resize(dim);
        for (VERTEX_t i = 0; i < dim; ++i)
        {
            matrix[i] = new BOOL_t[dim];
            memset(matrix[i],false,dim*sizeof(BOOL_t));
        }
        for (VERTEX_t i = 0; i < outv.size(); ++i)
            for (VERTEX_t j = 0; j < dim; ++j)
                for (VERTEX_t k = 0; k < dim; ++k)
                    matrix[j][k] += outv[i][j] && outv[i][k];
        tuples.resize(dim);
        for (VERTEX_t i = 0; i < dim; ++i)
            tuples[i] = make_setitr<setitrtuple<BOOL_t>>(dim,matrix[i]);
        auto res = make_setitr<setitrtuple2d<BOOL_t>>(tuples);
        for (VERTEX_t i = 0; i < outv.size(); ++i)
            free(outv[i]);

        return res;
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class Choiceset : public set
{
public:
    Choiceset( mrecords* recin ) : set( recin, "Choices", "All choice-functions, and empty if any tuple is empty")
    {
        valms v;
        v.t = mtset;
        nps.add_parameter(v.t, "tuple of tuples");
        bindnamedparams();
    }
    SETITR_ptr takemeas( neighborstype* ns, const params& ps) override
    {
        auto itr = make_setitr<setitrchoicefunctions>(raw_ptr(ps[0]->seti));
        return itr;
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};


class Choice2set : public set
{
public:
    Choice2set( mrecords* recin ) : set( recin, "Choice2s", "All choice-functions, using -1 for empty sets")
    {
        valms v;
        v.t = mtset;
        nps.add_parameter(v.t, "tuple of tuples");
        bindnamedparams();
    }
    SETITR_ptr takemeas( neighborstype* ns, const params& ps) override
    {
        auto itr = make_setitr<setitrchoicefunctions2>(*ps[0]->seti);
        return itr;
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class Mapsset : public set
{
public:
    Mapsset( mrecords* recin ) : set( recin, "Maps", "All maps from setsize in to setsize out")
    {
        valms v1;
        valms v2;
        v1.t = mtdiscrete;
        nps.add_parameter(v1.t, "From set size");
        v2.t = mtdiscrete;
        nps.add_parameter(v2.t, "To set size");
        bindnamedparams();
    }
    SETITR_ptr takemeas( neighborstype* ns, const params& ps) override
    {
        auto itr = make_setitr<setitrmaps>(ps[0]->v.iv, ps[1]->v.iv);
        return itr;
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};




#endif //FLAGCALC_MEAS_SETS1_H
