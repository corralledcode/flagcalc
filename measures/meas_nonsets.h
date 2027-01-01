//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_NONSETS_H
#define FLAGCALC_NONSETS_H
#include <random>

#include "../types/graphs.h"
#include "meas.h"
#include "sdp.h"
#include "utility"


class legacyembedscrit : public crit {
public:
    graphtype* flagg;
    neighbors* flagns;
    FP* fp;
    legacyembedscrit( mrecords* recin , neighbors* flagnsin,FP* fpin)
        : crit(recin , "embedsc","embeds type criterion"),
        flagg{flagnsin->g},flagns{flagnsin},fp{fpin} {}
    BOOL_t takemeas( neighborstype* ns, const params& ps ) override {
        return negated != (embedsquick(flagns, fp, ns, 1));
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx) override {
        return negated != (embedsquick(flagns, fp, (*this->rec->nsptrs)[idx], 1));
    }
    ~legacyembedscrit()
    {
        // freefps(fp,flagg->dim);
        // delete fp;
        // delete flagg;
        // delete flagns;
        // flagg = nullptr;
        // flagns = nullptr;
        // fp = nullptr;
    }
};

class embedstallyinternal : public tally { // this is a dinosaur and not used as a listed measure, only internally
public:
    graphtype* flagg;
    neighbors* flagns;
    FP* fp;
    embedstallyinternal( mrecords* recin , neighbors* flagnsin,FP* fpin)
        : tally(recin , "embedscmdlinet","embeds type tally"),
        flagg{flagnsin->g},flagns{flagnsin},fp{fpin} {}
    LONGINT takemeas( neighborstype* ns, const params& ps ) override {
        return embedscount(flagns, fp, ns);
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx) override {
        return embedscount(flagns, fp, (*this->rec->nsptrs)[idx]);
    }
    ~embedstallyinternal()
    {
        // freefps(fp,flagg->dim);
        // delete fp;
        // delete flagg;
        // delete flagns;
        // flagg = nullptr;
        // flagns = nullptr;
        // fp = nullptr;
    }
};

class kncrit : public crit
{
public:
    const VERTEX_t n;

    BOOL_t takemeas( neighborstype* ns, const params& ps) override {
        VERTEX_t mincnt;
        if (ps.empty() || ps[0]->t != mtdiscrete)
            mincnt = 1;
        else
            mincnt = ps[0]->v.iv;
        if (n <= 0)
            return true;
        graphtype* g = ns->g;
        VERTEX_t dim = g->dim;
        size_t foundcnt = 0;
        // Define test_fn as a lambda capturing target_sum and valid_count
        auto test_fn = [&](const std::vector<VERTEX_t>& subset) -> bool {
            bool complete = true;
            for (VERTEX_t i = 0; i < subset.size() && complete; ++i)
                for (VERTEX_t j = i+1; j < subset.size() && complete; ++j)
                    complete = complete && g->am->view.get_edge(subset[i],subset[j]);
            if (complete)
                foundcnt++;
            return foundcnt >= mincnt;
        };
        auto res = test_k_subsets_perm(range_to_n(dim),n,test_fn );
        return negated != res;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    kncrit( mrecords* recin , const VERTEX_t nin) : crit(recin ,"kn"+std::to_string(nin),"embeds K_" + std::to_string(nin) + " criterion"), n{nin}
    {
        nps.add_parameter(mtdiscrete, "n");
        bindnamedparams();
    }


};

inline bool embedskn(neighborstype* ns, const VERTEX_t n, const size_t mincnt)
{
    graphtype* g = ns->g;
    VERTEX_t dim = g->dim;
    size_t foundcnt = 0;
    // Define test_fn as a lambda capturing target_sum and valid_count
    auto test_fn = [&](const std::vector<VERTEX_t>& subset) -> bool {
        bool complete = true;
        for (auto i = 0; i < subset.size() && complete; ++i)
            for (auto j = i+1; j < subset.size() && complete; ++j)
                complete = complete && g->am->view.get_edge(subset[i],subset[j]);
        if (complete)
            foundcnt++;
        return foundcnt >= mincnt;
    };
    auto res = test_k_subsets_perm(range_to_n(dim),n,test_fn );
    return res;
}


class knpcrit : public crit {
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps ) override {
        size_t mincnt = 1;
        VERTEX_t knsz = 1;
        if (ps.size() >= 1 && ps[0]->t == measuretype::mtdiscrete) {
            knsz = ps[0]->v.iv;
            if (ps.size() == 2 && ps[1]->t == measuretype::mtdiscrete)
            {
                mincnt = ps[1]->v.iv;
            }
        }
        return embedskn(ns,knsz,mincnt) != negated;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    knpcrit( mrecords* recin  ) : crit( recin ,"Knc","Parameterized K_n criterion (parameters are complete set size and min count)") {
        valms p1 {};
        p1.t = measuretype::mtdiscrete;
        nps.add_parameter(mtdiscrete,"n");
        nps.add_parameter(mtdiscrete,"mincnt");
        bindnamedparams();
    }
};

inline bool embedsindn(neighborstype* ns, const VERTEX_t n, const size_t mincnt)
{
    graphtype* g = ns->g;
    VERTEX_t dim = g->dim;
    size_t foundcnt = 0;
    // Define test_fn as a lambda capturing target_sum and valid_count
    auto test_fn = [&](const std::vector<VERTEX_t>& subset) -> bool {
        bool ind = true;
        for (auto i = 0; i < subset.size() && ind; ++i)
            for (auto j = i+1; j < subset.size() && ind; ++j)
                ind = ind && !g->am->view.get_edge(subset[i],subset[j]);
        if (ind)
            foundcnt++;
        return foundcnt >= mincnt;
    };
    auto res = test_k_subsets_perm(range_to_n(dim),n,test_fn );
    return res;
}


class indnpcrit : public crit {
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps ) override {
        size_t mincnt = 1;
        VERTEX_t knsz = 1;
        if (ps.size() >= 1 && ps[0]->t == measuretype::mtdiscrete) {
            knsz = ps[0]->v.iv;
            if (ps.size() == 2 && ps[1]->t == measuretype::mtdiscrete)
            {
                mincnt = ps[1]->v.iv;
            }
        }
        return embedsindn(ns,knsz,mincnt) != negated;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    indnpcrit( mrecords* recin  ) : crit( recin ,"indnc","Parameterized Ind_n criterion (parameters are independent set size and min count)") {
        valms p1 {};
        p1.t = measuretype::mtdiscrete;
        nps.add_parameter(p1.t, "n");
        nps.add_parameter(p1.t, "mincnt");
        bindnamedparams();
    }
};

class Kntally : public tally
{
public:
    LONGINT takemeas( neighborstype* ns, const params& ps ) override
    {
        VERTEX_t ksz = 0;
        if (ps.size() >= 1 && ps[0]->t == mtdiscrete)
        {
            ksz = ps[0]->v.iv;
        }
        if (ksz <= 0)
            return true;
        graphtype* g = ns->g;
        VERTEX_t dim = g->dim;
        std::vector<size_t> subsets {};
        enumsizedsubsets(0,ksz,nullptr,0,dim,&subsets);

        bool found = false;
        size_t foundcnt = 0;
        size_t j = 0;
        const size_t l = subsets.size()/ksz;
        while (j < l) {
            found = true;
            for (VERTEX_t i = 0; found && (i < ksz); ++i) {
                for (VERTEX_t k = i+1; found && (k < ksz); ++k)
                    found = found && g->am->view.get_edge(subsets[j*ksz+i],subsets[j*ksz+k]);
            }
            foundcnt += (found ? 1 : 0);
            ++j;
        }
        return foundcnt;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Kntally( mrecords* recin ) : tally( recin, "Knt", "K_n embeddings tally" )
    {
        valms p1 {};
        p1.t = mtdiscrete;
        nps.add_parameter(p1.t, "n");
        bindnamedparams();
    }
};

class indntally : public tally
{
public:
    LONGINT takemeas( neighborstype* ns, const params& ps ) override
    {
        VERTEX_t ksz = 0;
        if (ps.size() >= 1 && ps[0]->t == mtdiscrete)
        {
            ksz = ps[0]->v.iv;
        }

        if (ksz <= 0)
            return true;

        graphtype* g = ns->g;
        VERTEX_t dim = g->dim;

        std::vector<size_t> subsets {};
        enumsizedsubsets(0,ksz,nullptr,0,dim,&subsets);

        bool found = false;
        size_t foundcnt = 0;
        size_t j = 0;
        const EDGE_t l = subsets.size()/ksz;
        while (j < l) {
            found = true;
            for (VERTEX_t i = 0; found && (i < ksz); ++i) {
                for (VERTEX_t k = i+1; found && (k < ksz); ++k)
                    found = found && !g->am->view.get_edge(subsets[j*ksz+i],subsets[j*ksz+k]);
            }
            foundcnt += (found ? 1 : 0);
            ++j;
        }
        return foundcnt;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    indntally( mrecords* recin ) : tally( recin, "indnt", "alpha, the tally of independent_n embeddings" )

    {
        valms p1 {};
        p1.t = mtdiscrete;
        nps.add_parameter(p1.t, "n");
        bindnamedparams();
    }
};

class embedscrit : public crit {
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps ) override {
        neighbors* flagns = ps[0]->v.nsv;

        VERTEX_t dim = flagns->g->dim;
        if (dim == 0)
            return !negated;
        /*
        FP* fp = (FP*)malloc(dim*sizeof(FP));
        for (VERTEX_t j = 0; j < dim; ++j) {
            fp[j].v=j;
            fp[j].ns = nullptr;
            fp[j].nscnt = dim;
            fp[j].parent = nullptr;
            fp[j].invert = false; // flagns->degrees[j] >= int((dim+1)/2);
        }*/
        auto r = negated != embedsgenerous(flagns,ns);
        return r;
        /*
        auto r = negated != (embedsgenerousquick(flagns, fp, ns, 1));
        freefps(fp,dim);
        return r;*/
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    embedscrit( mrecords* recin ) : crit( recin, "embedsgenerousc", "embeds the given graph as a subgraph" )

    {
        valms p1 {};
        p1.t = mtgraph;
        nps.add_parameter(p1.t, "H");
        bindnamedparams();
    }
    ~embedscrit() {}
};

class embedsinducedcrit : public crit {
public:
    // graphtype* flagg;
    // neighbors* flagns;
    BOOL_t takemeas( neighborstype* ns, const params& ps ) override {
        auto flagns = ps[0]->v.nsv;
        auto flagg = flagns->g;

        /*
        VERTEX_t dim = flagns->g->dim;
        FP* fp = (FP*)malloc(dim*sizeof(FP));
        for (VERTEX_t j = 0; j < dim; ++j) {
            fp[j].v=j;
            fp[j].ns = nullptr;
            fp[j].nscnt = dim;
            fp[j].parent = nullptr;
            fp[j].invert = flagns->degrees[j] >= int((dim+1)/2);
        }*/

        FP* fp = startfingerprint(*flagns);

        // takefingerprint(flagns,fp,flagns->g->dim);
        auto r = negated != (embedsquick(flagns, fp, ns, 1));
        freefps(fp,flagns->dim);
        return r;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    embedsinducedcrit( mrecords* recin ) : crit( recin, "embedsc", "embeds the given graph as an induced subgraph" )

    {
        valms p1 {};
        p1.t = mtgraph;
        nps.add_parameter(p1.t, "H");
        bindnamedparams();
    }
    ~embedsinducedcrit()
    {
        // delete flagg;
        // delete flagns;
        // flagg = nullptr;
        // flagns = nullptr;
    }
};


class hastopologicalminorcrit : public crit {
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps ) override {
        neighbors* flagns = ps[0]->v.nsv;

        auto r = negated != hastopologicalminorquick3(flagns, ns, 1);
        return r;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    hastopologicalminorcrit( mrecords* recin ) : crit( recin, "hastopologicalminorc", "has the given graph as a topological minor" )
    {
        valms p1 {};
        p1.t = mtgraph;
        nps.add_parameter(p1.t, "H");
        bindnamedparams();
    }

    ~hastopologicalminorcrit() {}
};

class hastopologicalminor4crit : public crit {
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps ) override {
        neighbors* flagns = ps[0]->v.nsv;
        auto r = negated != hastopologicalminorquick4(flagns, ns, 1);
        return r;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    hastopologicalminor4crit( mrecords* recin ) : crit( recin, "hastopologicalminorc4", "has the given graph as a topological minor (algorithm 4)" )

    {
        valms p1 {};
        p1.t = mtgraph;
        nps.add_parameter(p1.t, "H");
        bindnamedparams();
    }


    ~hastopologicalminor4crit() {}
};

class hasminorcrit : public crit {
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps ) override {
        neighbors* flagns = ps[0]->v.nsv;
        // auto r = negated != hasminorquick(flagns, ns, 1);
        auto r = negated != hasminor2(flagns,ns,1);
        return r;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    hasminorcrit( mrecords* recin ) : crit( recin, "hasminorc", "has the given graph as a minor" )

    {
        valms p1 {};
        p1.t = mtgraph;
        nps.add_parameter(p1.t, "H");
        bindnamedparams();
    }
    ~hasminorcrit() {}
};


class forestcrit : public crit {
public:
    forestcrit( mrecords* recin  ) : crit(recin ,"forestc","Forest criterion") {}
    BOOL_t takemeas( neighborstype* ns, const params& ps ) override
    {
        auto g = ns->g;
        VERTEX_t dim = g->dim;
        if (dim <= 0)
            return negated != true;
        auto visited = (VERTEX_t*)malloc(dim*sizeof(VERTEX_t));
        for (VERTEX_t i = 0; i < dim; ++i)
        {
            visited[i] = EMPTY_VERTEX;
        }
        visited[0] = 0;
        bool allvisited = false;
        while (!allvisited)
        {
            bool changed = false;
            for (VERTEX_t i = 0; i < dim; ++i)
            {
                if (visited[i] != EMPTY_VERTEX)
                {
                    for (VERTEX_t j = 0; j < ns->degrees[i]; ++j)
                    {
                        VERTEX_t nextv = ns->neighborslist[i*dim+j];
                        // loop = if a neighbor of vertex i is found in visited
                        // and that neighbor is not the origin of vertex i
                        bool loop = false;
                        if (visited[nextv] != EMPTY_VERTEX)
                            if (visited[nextv] != i)
                                if (visited[i] != nextv)
                                    loop = true;

                        if (loop)
                        {
                            free (visited);
                            return negated != false;
                        }
                        if (visited[nextv] == EMPTY_VERTEX)
                        {
                            visited[nextv] = i;
                            changed = true;
                        }
                    }
                }
            }
            if (!changed) {
                allvisited = true;
                int firstunvisited = 0;
                while( allvisited && (firstunvisited < dim))
                {
                    allvisited = allvisited && (visited[firstunvisited] != EMPTY_VERTEX);
                    ++firstunvisited;
                }
                if (allvisited)
                {
                    free (visited);
                    return negated != true;
                }
                visited[firstunvisited-1] = firstunvisited-1;
                changed = true;
            }
        }
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        params ps {};
        return takemeas( ns, ps );
    }
};

class treecrit : public crit
{
public:
    treecrit(mrecords* recin ) : crit(recin,"treec","Tree criterion") {}

    BOOL_t takemeas( neighborstype* ns, const params& ps ) override
    {
        auto g = ns->g;
        VERTEX_t dim = g->dim;
        if (dim <= 0)
            return true;
        auto visited = (VERTEX_t*)malloc(dim*sizeof(VERTEX_t));

        for (VERTEX_t i = 0; i < dim; ++i)
        {
            visited[i] = EMPTY_VERTEX;
        }

        visited[0] = 0;
        bool allvisited = false;
        while (!allvisited)
        {
            bool changed = false;
            for ( VERTEX_t i = 0; i < dim; ++i)
            {
                if (visited[i] != EMPTY_VERTEX)
                {
                    for (VERTEX_t j = 0; j < ns->degrees[i]; ++j)
                    {
                        VERTEX_t nextv = ns->neighborslist[i*dim+j];
                        // loop = if a neighbor of vertex i is found in visited
                        // and that neighbor is not the origin of vertex i
                        bool loop = false;
                        if (visited[nextv] != EMPTY_VERTEX)
                            if (visited[nextv] != i)
                                if (visited[i] != nextv)
                                    loop = true;

                        if (loop)
                        {
                            free (visited);
                            return negated != false;
                        }
                        if (visited[nextv] == EMPTY_VERTEX)
                        {
                            visited[nextv] = i;
                            changed = true;
                        }
                    }
                }
            }
            if (!changed) {
                allvisited = true;
                VERTEX_t firstunvisited = 0;
                while( allvisited && (firstunvisited < dim))
                {
                    allvisited = allvisited && (visited[firstunvisited] != EMPTY_VERTEX);
                    ++firstunvisited;
                }
                if (allvisited)
                {
                    free (visited);
                    return negated != true;
                } else {
                    free (visited);
                    return negated != false;
                }
            }
        }
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        params ps {};
        return takemeas( ns, ps );
    }
};


class truecrit : public crit{
protected:
public:
    BOOL_t takemeas(const WORKSPACEINDEX_t idx) override {
        return negated != true;
    }
    truecrit(mrecords* recin ) : crit(recin ,"truec","Always true") {}
};

class trianglefreecrit : public crit {
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps ) override {
        auto g = ns->g;
        VERTEX_t dim = g->dim;
        for (VERTEX_t n = 0; n < dim-2; ++n) {
            for (VERTEX_t i = n+1; i < dim-1; ++i) {
                if (g->am->view.get_edge(n,i)) {
                    for (VERTEX_t k = i+1; k < dim; ++k) {
                        if (g->am->view.get_edge(n,k) && g->am->view.get_edge(k,i))
                            return negated != false;
                    }
                }
            }
        }
        //std::cout << "Triangle free!\n";
        //osadjacencymatrix(std::cout, g);
        //std::cout << "\n";
        return negated != true;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas( ns, ps );
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        params ps {};
        return takemeas( ns, ps );
    }
    trianglefreecrit(mrecords* recin ) : crit(recin ,"cr1","Triangle-free crit") {}
};

/* antiquated: use truec
class boolcrit : public crit {
public:
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        return (double)true;
    }
    boolcrit(mrecords* recin) : crit( recin, "truem", "Always True measure") {}
};
*/

class dimtally : public tally {
public:
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        return ns->dim;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        return (*rec->gptrs)[idx]->dim;
    }
    dimtally(mrecords* recin) : tally( recin, "dimm", "Graph's dimension") {}
};

class edgecnttally : public tally {
public:
    LONGINT takemeas( neighborstype* ns, const params& ps ) override {
        return edgecnt(ns->g);
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        return edgecnt((*rec->gptrs)[idx]);
    }
    edgecnttally(mrecords* recin) : tally( recin, "edgecm", "Graph's edge count") {}
};

class avgdegreemeas : public meas {
public:
    double takemeas( neighborstype* ns, const params& ps ) override {
        LONGINT sum = 0;
        if (ns->dim == 0)
            return -1;
        for (VERTEX_t i = 0; i < ns->dim; ++i)
            sum += ns->degrees[i];
        return static_cast<double>(sum) / static_cast<double>(ns->dim);
    }
    double takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas( ns, ps );
    }
    avgdegreemeas(mrecords* recin) : meas(recin, "dm", "Graph's average degree") {}
};

class mindegreetally : public tally {
public:
    LONGINT takemeas( neighborstype* ns, const params& ps ) {
        VERTEX_t min = ns->maxdegree;
        for (VERTEX_t n = 0; n < ns->dim; ++n) {
            min = ns->degrees[n] < min ? ns->degrees[n] : min;
        }
        return min;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas( ns, ps );
    }
    mindegreetally(mrecords* recin) : tally(recin, "deltam", "Graph's minimum degree") {}
};

class maxdegreetally : public tally {
public:
    LONGINT takemeas( neighborstype* ns, const params& ps ) {
        return ns->maxdegree;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return ns->maxdegree;
    }
    maxdegreetally(mrecords* recin) : tally( recin, "Deltam", "Graph's maximum degree") {}
};

class randomtally : public tally {
public:
    LONGINT takemeas( neighborstype* ns, const params& ps ) override {

        // 1. Obtain a random seed from the hardware
        std::random_device rd;

        // 2. Initialize the standard Mersenne Twister engine with the seed
        std::mt19937 gen(rd());

        // 3. Define the inclusive range [min, max]
        std::uniform_int_distribution<int> distr(0, ps[0]->v.iv - 1);

        // 4. Generate the random number
        int random_num = distr(gen);
        return random_num;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas( ns, ps );
    }
    randomtally(mrecords* recin) : tally( recin, "randomt", "Random integer r, 0 <= r < n")
    {
        valms p1;
        p1.t = measuretype::mtdiscrete;
        nps.add_parameter(p1.t, "n");
        bindnamedparams();
    }
};


class legacygirthmeas : public meas {
    // "girth" is shortest cycle (Diestel p. 8)
protected:
    std::vector<graphtype*> cyclegraphs {};
    std::vector<neighbors*> cycleneighbors {};
    std::vector<FP*> cyclefps {};
public:
    legacygirthmeas(mrecords* recin) : meas(recin, "legacygirthm","(Legacy alg.) Graph's girth") {
        for (int n = 0; n < GRAPH_PRECOMPUTECYCLESCNT; ++n) {
            auto cycleg = cyclegraph(n);
            neighbors* cyclens = new neighbors(cycleg);
            cyclegraphs.push_back(cycleg);
            cycleneighbors.push_back(cyclens);
            auto cyclefp = (FP*)malloc(n*sizeof(FP));
            for (VERTEX_t i = 0; i < n; ++i) {
                cyclefp[i].ns = nullptr;
                cyclefp[i].nscnt = 0;
                cyclefp[i].v = i;
                cyclefp[i].parent = nullptr;
                cyclefp[i].invert = cyclens->degrees[i] >= static_cast<VERTEX_t>((n + 1) / 2); // = 2
            }
            takefingerprint(cyclens,cyclefp,n);
            cyclefps.push_back(cyclefp);
        }
    }
    ~legacygirthmeas() override {
        for (VERTEX_t i = 0; i < cyclefps.size(); ++i ) {
            freefps(cyclefps[i],i);
            free (cyclefps[i]);
        }
        for (VERTEX_t i = 0; i < cyclegraphs.size(); ++i) {
            delete cyclegraphs[i];
            delete cycleneighbors[i];
        }
    }

    double takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        VERTEX_t n = 3;
        graphtype* g = (*rec->gptrs)[idx];
        neighborstype* ns = (*rec->nsptrs)[idx];
        bool embedsbool = false;
        if (cyclegraphs.size() > g->dim) {
            while (!embedsbool && n <= g->dim) {
                embedsbool = embedsbool || embeds(cycleneighbors[n], cyclefps[n], ns, 1);
                ++n;
            }
            if (embedsbool)
                return n-1;
        }

        if (g->dim >= cyclegraphs.size()) {
            for (VERTEX_t j = cyclegraphs.size(); j <= g->dim; ++j) {
                auto cycleg = cyclegraph(j);
                neighbors* cyclens = new neighbors(cycleg);
                FP* cyclefp = (FP*)malloc(j*sizeof(FP));
                for (VERTEX_t i = 0; i < j; ++i) {
                    cyclefp[i].ns = nullptr;
                    cyclefp[i].nscnt = 0;
                    cyclefp[i].v = i;
                    cyclefp[i].parent = nullptr;
                    cyclefp[i].invert = cyclens->degrees[i] >= static_cast<VERTEX_t>(j + 1 / 2); // = 2
                }
                takefingerprint(cyclens,cyclefp,j);

                cyclegraphs.push_back(cycleg);
                cycleneighbors.push_back(cyclens);
                cyclefps.push_back(cyclefp);
            }
            while (!embedsbool && n <= g->dim) {
                embedsbool = embedsbool || embeds(cycleneighbors[n], cyclefps[n], ns,1);
                ++n;
            }
            if (embedsbool)
                return n-1;
        }
        if (!embedsbool) {
            return std::numeric_limits<double>::infinity();
        }
        return -1;
    }

};

class girthmeas : public meas {
public:
    girthmeas(mrecords* recin) : meas(recin, "girthm","Graph's girth") {}
    double takemeas( neighborstype* ns, const params& ps) override {
        auto g = ns->g;
        const VERTEX_t dim = g->dim;

        auto visited = static_cast<VERTEX_t*>(malloc(dim * sizeof(VERTEX_t)));
        memset(visited,0,dim*sizeof(VERTEX_t));

        auto originated = static_cast<VERTEX_t*>(malloc(dim * sizeof(VERTEX_t)));
        memset(originated,0,dim*sizeof(VERTEX_t));

        VERTEX_t mincyclesize = dim + 1;

        if (dim == 0)
        {
            free( visited );
            free( originated );
            return 0;
        }

        VERTEX_t startvertex = 0;
        VERTEX_t cyclesize = 1;
        visited[startvertex] = cyclesize;
        originated[startvertex] = startvertex + 1;
        while ((cyclesize <= dim) && (startvertex < dim))
        {
            for (VERTEX_t i = 0; i < dim; ++i)
            {
                if (visited[i] == cyclesize)
                {
                    for (VERTEX_t j = 0; j < ns->degrees[i]; ++j)
                    {
                        int n = ns->neighborslist[i*dim+j];
                        if (originated[i] != (n+1)) {
                            if (visited[n] > 0)
                            {
                                visited[n] = visited[n] + cyclesize - 1;
                                originated[n] = i+1;
                                mincyclesize = visited[n] < mincyclesize ? visited[n] : mincyclesize;
                            } else
                            {
                                visited[n] = cyclesize+1;
                                originated[n] = i+1;
                            }
                        }
                    }
                }
            }
            cyclesize++;
            if (cyclesize >= mincyclesize)
            {
                ++startvertex;
                if (startvertex < dim)
                {
                    cyclesize = 1;
                    memset(visited,0,dim*sizeof(VERTEX_t));
                    memset(originated,0,dim*sizeof(VERTEX_t));
                    visited[startvertex] = cyclesize;
                    originated[startvertex] = startvertex+1;
                } else
                    break;
            }
        }
        if (mincyclesize <= dim)
        {
            free( visited );
            free( originated);
            return mincyclesize;
        }

        free( visited );
        free( originated );
        return std::numeric_limits<double>::infinity();

    }
    double takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};



inline size_t cyclesearch( const graphtype* g, const neighborstype* ns, VERTEX_t* path, bool* visited, VERTEX_t n, const VERTEX_t limit )
{
    // if (limit < 3)
    // return;
    const VERTEX_t dim = g->dim;
    size_t res = 0;
    if (n >= limit)
    {
        bool r = g->am->view.get_edge(path[0],path[n-1]);
        res = r ? 1 : 0;
        return res;
    }
    VERTEX_t lastv = path[n-1];
    VERTEX_t d = ns->degrees[lastv];
    for (VERTEX_t i = 0; i < d; ++i )
    {
        VERTEX_t v = ns->neighborslist[lastv*dim + i];
        if (!visited[v])
        {
            path[n] = v;
            visited[v] = true;
            auto k = cyclesearch(g,ns,path,visited,n+1,limit);
            res += k;
            visited[v] = false;
        }
    }
    return res;
}

class ncycletally : public tally
{
public:
    ncycletally( mrecords* recin ) : tally (recin, "ncyclet", "Number of cycles of length n")
    {
        valms p1;
        p1.t = measuretype::mtdiscrete;
        nps.add_parameter(p1.t, "n");
        bindnamedparams();
    }
    LONGINT takemeas(neighborstype* ns, const params& ps) override {
        auto g = ns->g;
        VERTEX_t p;
        if (ps.size() > 0)
            switch (ps[0]->t)
            {
        case mtcontinuous: p = (int)ps[0]->v.dv; break;
        case mtdiscrete: p = ps[0]->v.iv; break;
            default: p = 0;
            }
        else
            p = 0;

        VERTEX_t dim = g->dim;
        if (dim < p || p < 3)
            return 0;

        auto path = static_cast<VERTEX_t*>(malloc(p * sizeof(VERTEX_t)));
        auto visited = static_cast<bool*>(malloc(dim * sizeof(bool)));
        memset(visited,0,dim*sizeof(bool));

        VERTEX_t res = 0;
        for (VERTEX_t startv = 0; startv < dim; ++startv)
        {
            path[0] = startv;
            memset(visited,0,dim*sizeof(bool));
            visited[startv] = true;
            res += cyclesearch(g,ns,path,visited,1,p);
        }

        free(path);
        free(visited);
        return res/(2*p);
    }
    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

};


class maxcliquetally : public tally {
public:
    maxcliquetally(mrecords* recin) : tally(recin,"cliquet","Graph's largest clique") {}
    LONGINT takemeas( neighborstype* ns, const params& ps) override {
        for (VERTEX_t n = 2; n <= ns->dim; ++n) {
            if (!embedskn(ns,n,1))
                return n-1;
        }
        return ns->dim;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class maxindtally : public tally {
public:
    maxindtally(mrecords* recin) : tally(recin,"alphat","Graph's largest independent set") {}
    LONGINT takemeas( neighborstype* ns, const params& ps) override {
        for (VERTEX_t n = 2; n <= ns->dim; ++n) {
            if (!embedsindn(ns,n,1))
                return n-1;
        }
        return ns->dim;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};


class connectedmeas : public meas
{
public:
    connectedmeas(mrecords* recin) : meas(recin, "connm", "Connected components number") {}
    double takemeas( neighborstype* ns, const params& ps ) override {
        graphtype* g = ns->g;
        VERTEX_t breaksize = EMPTY_VERTEX; // by default wait until all connected components are counted
        if (ps.size() > 0)
            breaksize = ps[0]->v.iv;
        return connectedcount( g, ns, breaksize );
    }
    double takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class connectedcrit : public crit {
public:
    connectedcrit( mrecords* recin ) : crit( recin, "connc", "Graph connected components less than criterion")
    {
        // the parameter is "less than" cutoff
        valms p1;
        p1.t = measuretype::mtdiscrete;
        nps.add_parameter(p1.t, "k");
        bindnamedparams();
    }
    BOOL_t takemeas(neighborstype* ns, const params& ps) override
    {
        if (ps.size() < 1)
            return false;
        double p;
        switch (ps[0]->t)
        {
        case mtcontinuous: p = ps[0]->v.dv; break;
        case mtdiscrete: p = (double)ps[0]->v.iv; break;
        default: p = 0;
        }
        auto cm = new connectedmeas( rec );
        bool res = cm->takemeas(ns,ps) < p;
        delete cm;
        return res;
    }
    BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        if (ps.size() < 1)
            return false;
        double p;
        switch (ps[0]->t)
        {
        case mtcontinuous: p = ps[0]->v.dv; break;
        case mtdiscrete: p = (double)ps[0]->v.iv; break;
        default: p = 0;
        }
        auto cm = new connectedmeas( rec );
        bool res = cm->takemeas(idx,ps) < p;
        delete cm;
        return res;
    }
};

class connected1crit : public crit {
public:
    connected1crit( mrecords* recin ) : crit( recin, "conn1c", "Graph 1-connected ") {}
    BOOL_t takemeas(neighborstype* ns, const params& ps) override
    {
        auto cm = new connectedmeas( rec );
        params pslocal {};
        valms p1;
        p1.t = measuretype::mtdiscrete;
        p1.v.iv = 2;
        pslocal.push_back(&p1);
        bool res = cm->takemeas(ns,pslocal) < 2;
        delete cm;
        return res;
    }
    BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        auto cm = new connectedmeas( rec );
        params pslocal {};
        valms p1;
        p1.t = measuretype::mtdiscrete;
        p1.v.iv = 2;
        pslocal.push_back(&p1);
        bool res = cm->takemeas(idx,pslocal) < 2;
        delete cm;
        return res;
    }
};

class radiusmeas : public meas
{
public:
    radiusmeas(mrecords* recin) : meas(recin, "radiusm", "Graph radius") {}
    double takemeas( neighborstype* ns, const params& ps ) override {
        graphtype* g = ns->g;
        VERTEX_t breaksize = EMPTY_VERTEX; // by default wait until finding the actual (minimal) radius
        if (ps.size() > 0)
            breaksize = ps[0]->v.iv;
        VERTEX_t dim = g->dim;
        if (dim <= 0)
            return 0;
        auto distances = static_cast<VERTEX_t*>(malloc(dim * dim * sizeof(VERTEX_t)));
        auto dextremes = static_cast<VERTEX_t*>(malloc(dim * sizeof(VERTEX_t)));
        for (VERTEX_t i = 0; i < dim; ++i)
        {
            dextremes[i] = EMPTY_VERTEX;
            for (VERTEX_t j = 0; j < dim; ++j)
                distances[i*dim + j] = EMPTY_VERTEX;
        }
        VERTEX_t v = EMPTY_VERTEX;
        VERTEX_t nextv = 0;
        bool changed = true;
        VERTEX_t distance = 0;
        v = nextv;
        distances[v*dim + v] = distance;
        while (v != EMPTY_VERTEX) {
            while (changed) {
                changed = false;
                for (int w = 0; w < dim; ++w) {
                    if (distances[v*dim + w] == distance ) {
                        for (VERTEX_t x = 0; x < ns->degrees[w]; ++x) {
                            VERTEX_t newv = ns->neighborslist[w*dim + x];
                            if (distances[v*dim + newv] == EMPTY_VERTEX) {
                                distances[v*dim + newv] = distance+1;
                                changed = true;
                            }
                        }
                    }
                }
                if (changed)
                    distance++;
            }
            dextremes[v] = distance;
            nextv = v;
            while (dextremes[nextv] != EMPTY_VERTEX) {
                nextv++;
                if (nextv >= dim)
                    nextv = 0;
                if (nextv == v)
                    break;
            }
            if (distances[v*dim + nextv] == EMPTY_VERTEX)
            {
                free(distances);
                free(dextremes);
                return std::numeric_limits<double>::infinity(); // the graph isn't connected
            }
            if ((breaksize >= 0) && (distance <= breaksize)) {
                double res = distance;
                for (VERTEX_t i = 0; i < dim; ++i)
                    if (distances[v*dim + i] == EMPTY_VERTEX)
                        res = std::numeric_limits<double>::infinity();
                free(distances);
                free(dextremes);
                return res;  // the parameterized break-out option
            }
            if (nextv == v) {
                v = EMPTY_VERTEX;
            } else {
                distance = 0;
                v = nextv;
                //nextvs.clear();
                changed = true;
                distances[v*dim + v] = distance;
            }
        }
        VERTEX_t min = dim + 1;
        for (VERTEX_t i = 0; i < dim; ++i) {
            //std::cout << dextremes[i] << "\n";
            min = dextremes[i] < min ? dextremes[i] : min;
        }
        free(distances);
        free(dextremes);
        return min;
    }
    double takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas( ns, ps );
    }
};

class radiuscrit : public crit
{
public:
    radiuscrit( mrecords* recin ) : crit( recin, "radiusc", "Radius less than criterion" )
    {
        // the parameter is "less than" cutoff
        nps.add_parameter(mtdiscrete,"max");
        bindnamedparams();
    }
    BOOL_t takemeas(neighborstype* ns, const params& ps) override
    {
        if (ps.size() < 1)
            return false;
        double p;
        switch (ps[0]->t)
        {
        case mtcontinuous: p = ps[0]->v.dv; break;
        case mtdiscrete: p = (double)ps[0]->v.iv; break;
        }
        auto rc = new radiusmeas( rec );
        bool res = rc->takemeas(ns,ps) < p;
        delete rc;
        return res;
    }
    BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        if (ps.size() < 1)
            return false;
        double p;
        switch (ps[0]->t)
        {
        case mtcontinuous: p = ps[0]->v.dv; break;
        case mtdiscrete: p = (double)ps[0]->v.iv; break;
        }
        auto rc = new radiusmeas( rec );
        bool res = rc->takemeas(idx,ps) < p;
        delete rc;
        return res;
    }
};

inline VERTEX_t recursecircumferencemeas( VERTEX_t* path, VERTEX_t pathsize, bool* visited, const graphtype* g, const neighborstype* ns, const size_t breaksize ) {
    if (pathsize == 0) {
        VERTEX_t respl = 0;
        bool found = true;
        VERTEX_t n = 0;
        while (found) {
            found = false;
            while (!found && n < g->dim) {
                found = !visited[n++];
            }
            if (found) {
                VERTEX_t newpath[] = {n-1};
                visited[n-1] = true;
                VERTEX_t newpl = recursecircumferencemeas(newpath,1,visited,g,ns,breaksize);
                if (breaksize > 2 && newpl > breaksize)
                    return newpl;
                //visited[n-1] = false;
                //for (int n = 0; n < g->dim; ++n) {
                //    int newpath[] = {n};
                //    int newpl = recursecircumferencemeas(newpath, 1, g, ns,breaksize);
                respl = (respl < newpl ? newpl : respl);
            }
        }
        return respl;
    }
    VERTEX_t respl = 0;
    auto newpath = new VERTEX_t[pathsize+1];
    for (VERTEX_t j = 0; j < pathsize; ++j) {
        newpath[j] = path[j];
    }
    for (VERTEX_t i = 0; i < ns->degrees[path[pathsize-1]]; ++i ) {
        VERTEX_t newpl = 0;
        VERTEX_t newv = ns->neighborslist[path[pathsize-1]*g->dim + i];
        VERTEX_t j = 0;
        bool found = false;
        for (; !found && (j < pathsize); ++j) {
            found = (path[j] == newv);
        }
        if (!found) {
            newpath[pathsize] = newv;
            visited[newv] = true;
            newpl = recursecircumferencemeas(newpath,pathsize+1,visited, g, ns,breaksize);
            //visited[newv] = false;
        } else {
            newpl = pathsize-j + 1;
        }
        if (breaksize > 2 && newpl > breaksize)
        {
            delete[] newpath;
            return newpl;
        }
        respl = (respl < newpl ? newpl : respl);
    }
    respl = respl == 2 ? 0 : respl;
    delete[] newpath;
    return respl;
}

inline size_t legacyrecursecircumferencemeas( VERTEX_t* path, VERTEX_t pathsize, const graphtype* g, const neighborstype* ns, const size_t breaksize ) {

    if (pathsize == 0) {
        VERTEX_t respl = 0;
        for (VERTEX_t n = 0; n < g->dim; ++n) {
            VERTEX_t newpath[] = {n};
            VERTEX_t newpl = legacyrecursecircumferencemeas(newpath, 1, g, ns,breaksize);
            respl = (respl < newpl ? newpl : respl);
        }
        return respl;
    }

    VERTEX_t respl = 0;
    for (VERTEX_t i = 0; i < ns->degrees[path[pathsize-1]]; ++i ) {
        VERTEX_t newpl = 0;
        auto newpath = new VERTEX_t[pathsize+1];
        VERTEX_t newv = ns->neighborslist[path[pathsize-1]*g->dim + i];
        bool found = false;
        VERTEX_t j = 0;
        for (; !found && (j < pathsize); ++j) {
            newpath[j] = path[j];
            found = (path[j] == newv);
        }
        if (!found) {
            newpath[pathsize] = newv;
            newpl = legacyrecursecircumferencemeas(newpath,pathsize+1, g, ns,breaksize);
        } else
            newpl = pathsize-j + 1;
        respl = (respl < newpl ? newpl : respl);
        delete[] newpath;
    }
    respl = respl == 2 ? 0 : respl;
    if (breaksize >= 3 && respl >= breaksize)
        return respl;

    return respl;
}

class circumferencemeas: public meas {
public:
    circumferencemeas(mrecords* recin) : meas(recin, "circm","Graph circumference") {}
    double takemeas( neighborstype* ns, const params& ps ) {
        graphtype* g = ns->g;

        VERTEX_t breaksize = EMPTY_VERTEX; // by default compute the largest circumference possible
        if (ps.size() > 0)
            breaksize = ps[0]->v.iv;

        VERTEX_t dim = g->dim;
        if (dim <= 0)
            return 0;

        auto visited = new bool [g->dim];
        for (VERTEX_t i = 0; i < g->dim; ++i)
            visited[i] = false;
        auto res = recursecircumferencemeas(nullptr,0,visited,g,ns,breaksize);
        delete[] visited;
        return res;
    }
    double takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {

        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas( ns, ps );
    }
};

class legacycircumferencemeas: public meas {
public:
    legacycircumferencemeas(mrecords* recin) : meas(recin, "lcircm","(Legacy alg.) Graph circumference") {}
    double takemeas( const WORKSPACEINDEX_t idx, const params& ps ) {
        graphtype* g = (*rec->gptrs)[idx];
        neighborstype* ns = (*rec->nsptrs)[idx];
        VERTEX_t breaksize = EMPTY_VERTEX; // by default compute the largest circumference possible
        if (ps.size() > 0)
            breaksize = ps[0]->v.iv;
        VERTEX_t dim = g->dim;
        if (dim <= 0)
            return 0;
        return static_cast<double>(legacyrecursecircumferencemeas(nullptr, 0, g, ns, breaksize));
    }
};

class circumferencecrit : public crit
{
public:
    circumferencecrit( mrecords* recin )
        : crit( recin, "circc", "Circumference greater than criterion" )
    {
        // the parameter is "greater than" cutoff
        valms p1;
        p1.t = measuretype::mtdiscrete;
        nps.add_parameter(p1.t, "min");
        bindnamedparams();
    }
    BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        graphtype* g = (*rec->gptrs)[idx];
        neighborstype* ns = (*rec->nsptrs)[idx];
        VERTEX_t breaksize = EMPTY_VERTEX; // by default compute the largest circumference possible
        double p;
        if (ps.size() > 0)
            switch (ps[0]->t)
         {
         case mtcontinuous: p = ps[0]->v.dv; break;
         case mtdiscrete: p = static_cast<double>(ps[0]->v.iv); break;
            default: p = 0;
            }
        else
            p = 0;
        breaksize = static_cast<VERTEX_t>(p);
        VERTEX_t dim = g->dim;
        if (dim <= 0)
            return 0;
        auto visited = new bool[g->dim];
//        memset(visited, false, g->dim * sizeof(bool)); NO TIME RIGHT NOW TO TEST THIS SPEEDIER ALTERNATIVE
        for (VERTEX_t i = 0; i < g->dim; ++i)
            visited[i] = false;
        auto res = recursecircumferencemeas(nullptr,0,visited,g,ns,breaksize) > breaksize;
        delete[] visited;
        return res;
    }
};

class diametermeas : public meas
{
public:
    diametermeas(mrecords* recin) : meas(recin, "diamm", "Graph diameter") {}
    double takemeas( neighborstype* ns, const params& ps ) override {
        graphtype* g = ns->g;
        VERTEX_t breaksize = EMPTY_VERTEX; // by default wait until finding the actual (maximal) diameter
        if (ps.size() > 0)
            breaksize = ps[0]->v.iv;
        VERTEX_t dim = g->dim;
        if (dim <= 0)
            return 0;
        auto distances = static_cast<VERTEX_t*>(malloc(dim * dim * sizeof(VERTEX_t)));
        auto dextremes = static_cast<VERTEX_t*>(malloc(dim * sizeof(VERTEX_t)));
        for (VERTEX_t i = 0; i < dim; ++i)
        {
            dextremes[i] = EMPTY_VERTEX;
            for (VERTEX_t j = 0; j < dim; ++j)
                distances[i*dim + j] = EMPTY_VERTEX;
        }
        VERTEX_t v = EMPTY_VERTEX;
        VERTEX_t nextv = 0;
        bool changed = true;
        VERTEX_t distance = 0;
        v = nextv;
        distances[v*dim + v] = distance;
        while (v != EMPTY_VERTEX) {
            while (changed) {
                changed = false;
                for (VERTEX_t w = 0; w < dim; ++w) {
                    if (distances[v*dim + w] == distance ) {
                        for (VERTEX_t x = 0; x < ns->degrees[w]; ++x) {
                            VERTEX_t newv = ns->neighborslist[w*dim + x];
                            if (distances[v*dim + newv] == EMPTY_VERTEX) {
                                distances[v*dim + newv] = 0; // replaced = itself + 1 (not seeing need to say other than 0)
                                changed = true;
                            }
                        }
                    }
                }
                if (changed)
                    distance++;
            }
            dextremes[v] = distance;
            nextv = v;
            while (dextremes[nextv] != EMPTY_VERTEX) {
                nextv++;
                if (nextv >= dim)
                    nextv = 0;
                if (nextv == v)
                    break;
            }
            if (distances[v*dim + nextv] == EMPTY_VERTEX)
            {
                free(distances);
                free(dextremes);
                return std::numeric_limits<double>::infinity(); // the graph isn't connected, so diameter is infinite
            }
            if (distance >= breaksize) {
                double res = distance;
                for (VERTEX_t i = 0; i < dim; ++i)
                    if (distances[v*dim + i] == EMPTY_VERTEX)
                        res = std::numeric_limits<double>::infinity();
                free(distances);
                free(dextremes);
                return res;  // the parameterized break-out option
            }
            if (nextv == v) {
                v = EMPTY_VERTEX;
            } else {
                distance = 0;
                v = nextv;
                //nextvs.clear();
                changed = true;
                distances[v*dim + v] = distance;
            }
        }
        VERTEX_t max = 0;
        for (VERTEX_t i = 0; i < dim; ++i) {
            //std::cout << dextremes[i] << "\n";
            max = dextremes[i] > max ? dextremes[i] : max;
        }
        free(distances);
        free(dextremes);
        return max;
    }
    double takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {

        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas( ns, ps );
    }
};

class diametercrit : public crit
{
public:
    diametercrit( mrecords* recin ) : crit( recin, "diamc", "Diameter greater than criterion")
    {
        // the parameter is "greater than" cutoff
        nps.add_parameter(mtdiscrete,"min");
        bindnamedparams();
    }
    BOOL_t takemeas(neighborstype* ns, const params& ps) override
    {
        if (ps.size() < 1)
            return false;
        double p;
        if (ps.size() > 0)
            switch (ps[0]->t)
            {
        case mtcontinuous: p = ps[0]->v.dv; break;
        case mtdiscrete: p = (double)ps[0]->v.iv; break;
            }
        auto dm = new diametermeas( rec );
        bool res = dm->takemeas(ns,ps) > p;
        delete dm;
        return res;
    }
    BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        if (ps.size() < 1)
            return false;
        double p;
        if (ps.size() > 0)
            switch (ps[0]->t)
            {
        case mtcontinuous: p = ps[0]->v.dv; break;
        case mtdiscrete: p = (double)ps[0]->v.iv; break;
            }
        auto dm = new diametermeas( rec );
        bool res = dm->takemeas(idx,ps) > p;
        delete dm;
        return res;
    }
};



class embedsinducedtally : public tally {
public:
    embedsinducedtally( mrecords* recin ) : tally {recin , "embedst","embeds induced type tally"} {
        valms p1 {};
        p1.t = measuretype::mtgraph;
        nps.add_parameter(p1.t, "subgraph");
        bindnamedparams();
    }
    LONGINT takemeas( neighborstype* ns, const params& ps ) override {

        neighborstype* subns = ps[0]->v.nsv;
        VERTEX_t dim = subns->g->dim;
        FP* fp = (FP*)malloc(dim*sizeof(FP));
        for (VERTEX_t j = 0; j < dim; ++j) {
            fp[j].v=j;
            fp[j].ns = nullptr;
            fp[j].nscnt = dim;
            fp[j].parent = nullptr;
            fp[j].invert = subns->degrees[j] >= static_cast<VERTEX_t>((dim + 1) / 2);
        }
        takefingerprint(subns,fp,dim);
        ams a;
        a.t = mtdiscrete;

        return embedscount(subns, fp, ns);
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    ~embedsinducedtally() {}
};

class embedstally : public tally {
public:
    embedstally( mrecords* recin ) : tally {recin , "embedsgeneroust","embeds type tally"} {
        valms p1 {};
        p1.t = measuretype::mtgraph;
        nps.add_parameter(p1.t, "subgraph");
        bindnamedparams();
    }
    LONGINT takemeas( neighborstype* ns, const params& ps ) override {

        neighborstype* subns = ps[0]->v.nsv;
        VERTEX_t dim = subns->g->dim;
        FP* fp = (FP*)malloc(dim*sizeof(FP));
        for (VERTEX_t j = 0; j < dim; ++j) {
            fp[j].v=j;
            fp[j].ns = nullptr;
            fp[j].nscnt = dim;
            fp[j].parent = nullptr;
            fp[j].invert = false; // subns->degrees[j] >= int((dim+1)/2);
        }
        takefingerprint(subns,fp,dim, false);
        ams a;
        a.t = mtdiscrete;

        return embedsgenerouscount(subns, fp, ns);
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    ~embedstally() {}
};


class kconnectedcrit : public crit {
// Diestel, Grath Theory, p. 11
    public:
    kconnectedcrit( mrecords* recin ) : crit( recin, "kconnc", "Graph k-connected")
    {
        valms p1 {};
        p1.t = mtdiscrete;
        nps.add_parameter(p1.t, "k");
        bindnamedparams();
    }
    BOOL_t takemeas(neighborstype* ns, const params& ps) override
    {
        VERTEX_t k = 0;
        // if (ps.size() > 0 && ps[0]->t == mtdiscrete)
        k = ps[0]->v.iv;
        graphtype* g = ns->g;
        return kconnectedfn( g, ns, k);
    }
    BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class kappatally : public tally {
// Diestel, Graph Theory, page 12
public:
    kappatally( mrecords* recin ) : tally( recin, "kappat", "kappa: max k-connectedness") {}
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        VERTEX_t k = g->dim;
        bool res = false;
        while (!res && --k > 0)
            res = kconnectedfn( g, ns, k );
        return k;
    }
    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class ledgeconnectedcrit : public crit {
// Diestel, Grath Theory, p. 12
public:
    ledgeconnectedcrit( mrecords* recin ) : crit( recin, "ledgeconnc", "Graph l-edge-connected ")
    {
        valms p1;
        p1.t = mtdiscrete;
        nps.add_parameter(p1.t, "l");
        bindnamedparams();
    }
    BOOL_t takemeas(neighborstype* ns, const params& ps) override
    {
        int l = 0;
        if (ps.size() > 0 && ps[0]->t == mtdiscrete)
            l = ps[0]->v.iv;
        graphtype* g = ns->g;
        return ledgeconnectedfn( g, ns, l);
    }

    BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class lambdatally : public tally {
// Diestel, Graph Theory, page 12
public:
    lambdatally( mrecords* recin ) : tally( recin, "lambdat", "lambda: max l-edge-connectedness") {}
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        int l = g->dim;
        bool res = false;
        while (!res && --l > 0)
            res = ledgeconnectedfn( g, ns, l );
        return l;
    }
    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class vdtally : public tally {
public:
    vdtally( mrecords* recin ) : tally( recin, "vdt", "vertex degree")
    {
        valms p1;
        p1.t = mtdiscrete;
        nps.add_parameter(p1.t, "v");
        bindnamedparams();
    }
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        VERTEX_t v = 0;
        if (ps.size() > 0)
            v = ps[0]->v.iv;
        return ns->degrees[v];
    }
    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        VERTEX_t v = 0;
        if (ps.size() > 0)
            v = ps[0]->v.iv;
        return ns->degrees[v];
    }
};

class acrit : public crit {
public:
    acrit( mrecords* recin ) : crit( recin, "ac", "vertices adjacent")
    {
        nps.add_parameter(mtdiscrete,"v1");
        nps.add_parameter(mtdiscrete,"v2");
        bindnamedparams();
    }
    BOOL_t takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        VERTEX_t v1;
        VERTEX_t v2;
//        if (ps.size() == 2)
//        {
            v1 = ps[0]->v.iv;
            v2 = ps[1]->v.iv;
            return g->am->view.get_edge(v1,v2);
//        } else
//        {
//            std::cout << "Wrong number of parameters to ac\n";
//            exit(-1);
//        }
    }
    BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        graphtype* g = (*rec->gptrs)[idx];
        // neighborstype* ns = (*rec->nsptrs)[idx];
        VERTEX_t v1;
        VERTEX_t v2;
//        if (ps.size() == 2)
//        {
            v1 = ps[0]->v.iv;
            v2 = ps[1]->v.iv;
            return g->am->view.get_edge(v1,v2);
//        } else
//        {
//            std::cout << "Wrong number of parameters to ac\n";
//            exit(-1);
//        }
    }
};



class eadjcrit : public crit {
public:
    eadjcrit( mrecords* recin ) : crit( recin, "eadjc", "edges adjacent")
    {
        nps.add_parameter(mtset,"e1");
        nps.add_parameter(mtset,"e2");
        bindnamedparams();
    }
    BOOL_t takemeas(neighborstype* ns, const params& ps) override
    {
//        if (ps.size() == 2) {
//            if (ps[0]->t != mtset || ps[1]->t != mtset)
//            {
//                std::cout << "Non set types passed to eadjc\n";
//                return false;
//            }
            bool res;
            auto itra = ps[0]->seti->getitrpos(false);
            auto itrb = ps[1]->seti->getitrpos(false);
            valms a1 = itra.getnext();
            valms b1 = itrb.getnext();
            valms a2 = itra.getnext();
            valms b2 = itrb.getnext();
            res = (a1 == b1 && !(a2 == b2)) || (a2 == b2 && !(a1 == b1)) || (a1 == b2 && a2 != b1) || (a2 == b1 && a1 != b2);
            // delete itra;
            // delete itrb;
            return res;
//        }
//        std::cout << "Incorrect number of parameters passed to eadjc\n";
//        return false;
    }
    BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        return takemeas(nullptr,ps);
    }
};



class sizetally : public tally {
public:
    sizetally( mrecords* recin ) : tally( recin, "st", "set size tally")
    {
        valms p1;
        p1.t = mtset;
        nps.add_parameter(p1.t, "set");
        bindnamedparams();
    }
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        return ps[0]->seti->getsize();
    }
    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        return ps[0]->seti->getsize();
    }
};

class lengthtally : public tally {
public:
    lengthtally( mrecords* recin ) : tally( recin, "lt", "tuple length tally")
    {
        valms p1;
        p1.t = mttuple;
        nps.add_parameter(p1.t, "tuple");
        bindnamedparams();
    }
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
//        if (ps.size() == 1) {
            return ps[0]->seti->getsize();
//        }
//        std::cout << "Incorrect number of parameters passed to lengthtally\n";
//        return 0;
    }
    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
//        if (ps.size() == 1) {
            return ps[0]->seti->getsize();
//        }
//        std::cout << "Incorrect number of parameters passed to lengthtally\n";
//        return 0;
    }
};

class pctally : public tally {
public:
    pctally( mrecords* recin ) : tally( recin, "pct", "vertices path connected tally")
    {
        valms p1;
        p1.t = mtdiscrete;
        valms p2;
        p2.t = mtdiscrete;
        nps.add_parameter(p1.t, "v1");
        nps.add_parameter(p2.t, "v2");
        bindnamedparams();
    }
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        //osadjacencymatrix(std::cout, g);
//        if (ps.size() == 2) {
            // std::cout << ps[0]->v.iv << " iv " << ps[1]->v.iv << "\n";
            return pathsbetweencount(g,ns,ps[0]->v.iv, ps[1]->v.iv);
//        }
//        return 0;
    }
    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class cyclesvtally : public tally {
public:
    cyclesvtally( mrecords* recin ) : tally( recin, "cyclesvt", "cycles around a vertex tally")
    {
        valms p1;
        p1.t = mtdiscrete;
        nps.add_parameter(p1.t, "v");
        bindnamedparams();
    }
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        //osadjacencymatrix(std::cout, g);
//        if (ps.size() == 1) {
            // std::cout << ps[0]->v.iv << " iv " << ps[1]->v.iv << "\n";
            return cyclesvcount(g,ns,ps[0]->v.iv); // undirected (cf. Diestel p 6-10) is half of directed
//        } else
//            std::cout << "Incorrect number of parameters passed to cyclesvtally\n";
//        return 0;
    }
    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class cyclestally : public tally {
public:
    cyclestally( mrecords* recin ) : tally( recin, "cyclest", "All cycles tally") {}
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        //osadjacencymatrix(std::cout, g);
//        if (ps.size() == 0) {
            // std::cout << ps[0]->v.iv << " iv " << ps[1]->v.iv << "\n";
            return cyclescount(g,ns); // undirected (cf. Diestel p 6-10) is half of directed
//        } else
//            std::cout << "Incorrect number of parameters passed to cyclestally\n";
//        return 0;
    }
    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class ecrit : public crit
{
public:
    ecrit( mrecords* recin ) : crit( recin, "ec", "Edge holds in graph")
    {
        valms p1;
        p1.t = mtset;
        nps.add_parameter(p1.t, "e");
        bindnamedparams();
    }
    BOOL_t takemeas( neighborstype* ns, const params& ps) override
    {
//        if (ps.size() != 1)
//            return false;
        graphtype* g = ns->g;
        auto itr = ps[0]->seti->getitrpos(false);
        bool res = g->am->view.get_edge(itr.getnext().v.iv,itr.getnext().v.iv);
        // delete itr;
        return res;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class idxtally : public tally
{
public:
    idxtally( mrecords* recin ) : tally( recin, "idxt", "Index into an integer-comprised set")
    {
        valms p1;
        p1.t = mtset;
        nps.add_parameter(p1.t, "set");
        p1.t = mtdiscrete;
        nps.add_parameter(p1.t, "idx");
        bindnamedparams();
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
//        if (ps.size() != 2)
//        {
//            std::cout << "Wrong number of parameters to idxt\n";
//        }
        auto itr = ps[0]->seti->getitrpos(false);
        if (itr.ended())
        {
            std::cout << "idxs called on empty set\n";
            return -1;  // better error-catching needed here
        }
        int res = itr.getnext().v.iv;
        for (VERTEX_t i = 0; i < ps[1]->v.iv && !itr.ended(); ++i)
        {
            res = itr.getnext().v.iv;
        }
        // delete itr;
        return res;
    }
};


class bipcrit : public crit
{
public:
    bipcrit( mrecords* recin ) : crit( recin, "bipc", "Bipartite")
    {
        valms p1;
        p1.t = mtset;
        nps.add_parameter(p1.t, "setA");
        nps.add_parameter(p1.t, "setB");
        bindnamedparams();
    }
    BOOL_t takemeas( neighborstype* ns, const params& ps) override
    {
//        if (ps.size() != 2)
//            return false;
        graphtype* g = ns->g;
        setitrint* left = nullptr;
        setitrint* right = nullptr;
        bool all = true;
        if (auto slparent = dynamic_cast<setitrint*>(raw_ptr(ps[0]->seti)))
            if (auto srparent = dynamic_cast<setitrint*>(raw_ptr(ps[1]->seti)))
            {
                left = slparent;
                right = srparent;
            }
        if (!left || !right)
        {
            std::cerr << "Unknown class type passed to bipc, expecting setitrint or setitrsubset\n";
            return false;
        }
                /*
                for (VERTEX_t i = 0; i <= sl->maxint; ++i)
                    if (sl->elts[i])
                    {
                        int j = 0;
                        while (all && j <= sr->maxint)
                        {
                            all = all && (!sr->elts[j] || g->adjacencymatrix[i*g->dim + j]);
                            ++j;
                        }
                    }
                for (VERTEX_t j = 0; all && (j <= sr->maxint); ++j)
                    if (sr->elts[j])
                    {
                        int i = 0;
                        while (all && i <= sl->maxint)
                        {
                            all = all && (!sl->elts[i] || g->adjacencymatrix[i*g->dim + j]);
                            ++i;
                        }
                    }
                    */  // the above code commented out per Diestel's definition (p 17)

        if (left->sz_parentset <= 0 || right->sz_parentset <= 0)
            return false;
        for (VERTEX_t i = 0; all && (i < left->sz_parentset); ++i)
            for (VERTEX_t j = i+1; all && (j < left->sz_parentset); ++j)
                all = !left->test(i) || !left->test(j) || !(g->am->view.get_edge(i,j));
        for (VERTEX_t i = 0; all && (i < right->sz_parentset); ++i)
            for (VERTEX_t j = i+1; all && (j < right->sz_parentset); ++j)
                all = !right->test(i) || !right->test(j) || !(g->am->view.get_edge(i,j));
        return all;

        std::cout << "Non-integer (non-vertex) set passed to bipcrit\n";
        return false;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class Ntally : public tally {
// Diestel p. ??
public:
    Ntally( mrecords* recin ) : tally( recin, "Nt", "Neighbors of a vertex set")
    {
        valms p1;
        p1.t = mtset;
        nps.add_parameter(p1.t, "v");
        bindnamedparams();
    }
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
//        if (ps.size() == 1) {
            auto s = ps[0]->seti->getitrpos(false);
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
            for (VERTEX_t i = 0; i < g->dim; ++i)
                if (S[i])
                    for (VERTEX_t j = 0; j < ns->degrees[i]; ++j)
                    {
                        VERTEX_t nbr = ns->neighborslist[i*g->dim + j];
                        cnt += (!N[nbr] && !S[nbr]) ? 1 : 0;
                        N[nbr] = true;
                    }
            free(N);
            free(S);
            // delete s;
            return cnt;
 //       }
 //       std::cout << "Wrong number of parameters or parameter types passed to Ntally\n";
 //       return 0;
    }
    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns, ps);
    }
};


class Nsscrit : public crit {
    // Diestel p. ??
    // note it doesn't check the case of overlapping sets
public:
    Nsscrit( mrecords* recin ) : crit( recin, "Nssc", "Neighboring vertex sets")
    {
        valms p1;
        valms p2;
        p1.t = mtset;
        p2.t = mtset;
        nps.add_parameter(p1.t, "setA");
        nps.add_parameter(p2.t, "setB");
        bindnamedparams();
    }
    BOOL_t takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
//        if (ps.size() == 2 && (ps[0]->t == mtset || ps[0]->t == mttuple) && (ps[1]->t == mtset || ps[1]->t == mttuple) ) {
            auto s1 = ps[0]->seti->getitrpos(false);
            auto s2 = ps[1]->seti->getitrpos(false);
            bool res = false;
            while (!s1.ended() && !res)
            {
                VERTEX_t v1 = s1.getnext().v.iv;
                while (!s2.ended() && !res)
                {
                    VERTEX_t v2 = s2.getnext().v.iv;
                    res = res || g->am->view.get_edge(v1,v2);
                }
                s2.reset();
            }
            // delete s1;
            // delete s2;
            return res;
//        }
//        std::cout << "Wrong number or types of parameters passed to Nssc\n";
//        return false;
    }
    BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns, ps);
    }
};

class Nsstally : public tally {
    // cf. Diestel p. 187
    // note it doesn't check the case of overlapping sets
public:
    Nsstally( mrecords* recin ) : tally( recin, "Nsst", "Number of X-Y edges (X,Y disjoint sets)")
    {
        valms p1;
        p1.t = mtset;
        valms p2;
        p2.t = mtset;
        nps.add_parameter(p1.t, "setA");
        nps.add_parameter(p2.t, "setB");
        bindnamedparams();
    }
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
//        if (ps.size() == 2 && (ps[0]->t == mtset || ps[0]->t == mttuple) && (ps[1]->t == mtset || ps[1]->t == mttuple) ) {
            auto s1 = ps[0]->seti->getitrpos(false);
            auto s2 = ps[1]->seti->getitrpos(false);
            VERTEX_t res = 0;

            auto vertices = static_cast<bool*>(malloc(g->dim * sizeof(bool)));
            memset (vertices, false, g->dim * sizeof(bool));
            while (!s2.ended())
                vertices[s2.getnext().v.iv] = true;

            while (!s1.ended())
            {
                VERTEX_t v1 = s1.getnext().v.iv;
                for (VERTEX_t i = 0; i < g->dim; ++i) {
                    if (vertices[i])
                        res += g->am->view.get_edge(v1,i) ? 1 : 0;
                }
            }
            // delete s1;
            // delete s2;
            free(vertices);
            return res;
//        }
//        std::cout << "Wrong number or types of parameters passed to Nsst\n";
//        return false;
    }

    LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns, ps);
    }
};

// Function to check if it's safe to color a vertex with a
// given color
inline bool isSafe(VERTEX_t v, const std::vector<std::vector<VERTEX_t> >& graph,
            const std::vector<VERTEX_t>& color, VERTEX_t c)
{
    for (VERTEX_t neighbor : graph[v]) {
        if (color[neighbor] == c) {
            return false; // If any adjacent vertex has the
            // same color, it's not safe
        }
    }
    return true;
}

// Backtracking function to find a valid coloring
inline bool graphColoringUtil(VERTEX_t v,
                    const std::vector<std::vector<VERTEX_t> >& graph,
                    std::vector<VERTEX_t>& color, VERTEX_t m)
{
    if (v == graph.size()) {
        return true; // All vertices are colored, a solution
        // is found
    }

    for (VERTEX_t c = 0; c <= m; ++c) {
        if (isSafe(v, graph, color, c)) {
            color[v] = c;

            // Recur for the next vertices
            if (graphColoringUtil(v + 1, graph, color, m)) {
                return true;
            }

            // Backtrack
            color[v] = EMPTY_VERTEX;
        }
    }

    return false; // No solution found for this coloring
}

// Main function to find chromatic number
inline int graphColoring(const std::vector<std::vector<VERTEX_t> >& graph, VERTEX_t m)
{
    VERTEX_t n = static_cast<VERTEX_t>(graph.size());
    std::vector<VERTEX_t> color(n, EMPTY_VERTEX);

    if (!graphColoringUtil(0, graph, color, m)) {
        // std::cout << "No feasible solution exists";
        return 0;
    }

    // Print the solution
    // std::cout << "Vertex colors: ";
    // for (int c : color) {
        // std::cout << c << " ";
    // }
    // std::cout << std::endl;

    // Count unique colors to determine chromatic number
    std::unordered_set<VERTEX_t> uniqueColors(color.begin(),
                                    color.end());
    return static_cast<VERTEX_t>(uniqueColors.size());
}

inline std::vector<VERTEX_t> graphColoringtuple(const std::vector<std::vector<VERTEX_t> >& graph, VERTEX_t m)
{
    VERTEX_t n = graph.size();
    std::vector<VERTEX_t> color(n, EMPTY_VERTEX);

    if (!graphColoringUtil(0, graph, color, m)) {
        // std::cout << "No feasible coloring solution exists";
        return {};
    }

    // Print the solution
    // std::cout << "Vertex colors: ";
    // for (int c : color) {
        // std::cout << c << " ";
    // }
    // std::cout << std::endl;

    // Count unique colors to determine chromatic number
    return color;
}



#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

using VERTEX_t = uint32_t;

class BitGraphColoring {
    VERTEX_t dim;
    size_t words_per_row;
    const uint64_t* adj; // dim * words_per_row bit-packed adjacency matrix

    std::vector<VERTEX_t> order;          // Vertices ordered by descending degree
    std::vector<uint64_t> color_sets;     // max_colors * words_per_row bitmasks
    VERTEX_t best_colors;

    // Checks in O(words_per_row) if vertex v has ANY neighbor in color class c
    bool has_neighbor_in_color(VERTEX_t v, VERTEX_t c) const noexcept {
        const uint64_t* row = adj + static_cast<size_t>(v) * words_per_row;
        const uint64_t* cset = color_sets.data() + static_cast<size_t>(c) * words_per_row;

        for (size_t w = 0; w < words_per_row; ++w) {
            if ((row[w] & cset[w]) != 0) {
                return true; // Conflict found in this 64-vertex word
            }
        }
        return false;
    }

    // Greedy coloring to get an immediate upper bound on chi(G)
    VERTEX_t greedy_upper_bound() {
        std::fill(color_sets.begin(), color_sets.end(), 0ULL);
        VERTEX_t num_colors = 0;

        for (VERTEX_t idx = 0; idx < dim; ++idx) {
            VERTEX_t v = order[idx];
            const size_t w_idx = v >> 6;
            const uint64_t mask = 1ULL << (v & 63);

            VERTEX_t chosen = num_colors;
            for (VERTEX_t c = 0; c < num_colors; ++c) {
                if (!has_neighbor_in_color(v, c)) {
                    chosen = c;
                    break;
                }
            }
            if (chosen == num_colors) {
                ++num_colors;
            }
            color_sets[static_cast<size_t>(chosen) * words_per_row + w_idx] |= mask;
        }
        return num_colors;
    }

    // Branch-and-bound backtracking
    void backtrack(VERTEX_t idx, VERTEX_t colors_used) {
        // Prune: cannot beat best_colors
        if (colors_used >= best_colors) {
            return;
        }
        // All vertices colored
        if (idx == dim) {
            best_colors = colors_used;
            return;
        }

        VERTEX_t v = order[idx];
        const size_t w_idx = v >> 6;
        const uint64_t mask = 1ULL << (v & 63);

        // 1. Try existing colors 0 .. colors_used - 1
        for (VERTEX_t c = 0; c < colors_used; ++c) {
            if (!has_neighbor_in_color(v, c)) {
                size_t offset = static_cast<size_t>(c) * words_per_row + w_idx;
                color_sets[offset] |= mask;          // Add v to color c
                backtrack(idx + 1, colors_used);
                color_sets[offset] &= ~mask;         // Remove v from color c
            }
        }

        // 2. Try opening a single new color (colors_used), only if it can beat best_colors
        // Symmetry breaking: never skip an empty color index
        if (colors_used + 1 < best_colors) {
            size_t offset = static_cast<size_t>(colors_used) * words_per_row + w_idx;
            color_sets[offset] |= mask;
            backtrack(idx + 1, colors_used + 1);
            color_sets[offset] &= ~mask;
        }
    }

public:
    BitGraphColoring(const uint64_t* adj_bits, VERTEX_t n)
        : dim(n),
          words_per_row((static_cast<size_t>(n) + 63) / 64),
          adj(adj_bits),
          order(n),
          color_sets(static_cast<size_t>(n) * words_per_row, 0ULL),
          best_colors(n) {}

    VERTEX_t chromatic_number() {
        if (dim == 0) return 0;

        // Compute degrees via hardware popcount and sort vertices largest-degree first
        std::vector<VERTEX_t> deg(dim, 0);
        for (VERTEX_t u = 0; u < dim; ++u) {
            const uint64_t* row = adj + static_cast<size_t>(u) * words_per_row;
            VERTEX_t d = 0;
            for (size_t w = 0; w < words_per_row; ++w) {
                d += static_cast<VERTEX_t>(std::popcount(row[w]));
            }
            deg[u] = d;
        }

        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](VERTEX_t a, VERTEX_t b) {
            return deg[a] > deg[b];
        });

        // Start with greedy upper bound, then clear color_sets for exact search
        best_colors = greedy_upper_bound();
        std::fill(color_sets.begin(), color_sets.end(), 0ULL);

        // Pin the highest-degree vertex to color 0 to break initial symmetry
        VERTEX_t first = order[0];
        color_sets[first >> 6] |= (1ULL << (first & 63));
        backtrack(1, 1);

        return best_colors;
    }
};






inline std::vector<std::vector<VERTEX_t>> convertadjacencymatrix( neighborstype* ns )
{
    std::vector<std::vector<VERTEX_t>> out;
    out.resize(ns->dim);
    for (VERTEX_t n = 0; n < ns->dim; ++n)
    {
        std::vector<VERTEX_t> neighbors {};
        for (VERTEX_t i = 0; i < ns->degrees[n]; ++i)
        {
            neighbors.push_back( ns->neighborslist[n*ns->dim + i]);
        }
        out[n] = neighbors;
    }
    // for (auto a : out)
    // {
    // for (auto b : a)
    // std::cout << b << " ";
    // std::cout << "\n";
    // }
    // std::cout << std::endl;

    return out;
}


using VERTEX_t = uint32_t;

struct GreedyColorResult {
    VERTEX_t num_colors;
    std::vector<VERTEX_t> colors; // colors[v] is the 0-based color assigned to vertex v
};

// Returns both the number of colors used and the 0-based vertex coloring.
// Set welsh_powell = true to order vertices by descending degree (usually uses fewer colors);
// set false to color in natural vertex order 0 .. dim - 1.
inline GreedyColorResult greedy_bit_coloring(const uint64_t* adj_bits,
                                             VERTEX_t dim,
                                             bool welsh_powell = true) {
    if (dim == 0) {
        return {0, {}};
    }

    const size_t words_per_row = (static_cast<size_t>(dim) + 63) / 64;

    // 1. Determine vertex processing order
    std::vector<VERTEX_t> order(dim);
    std::iota(order.begin(), order.end(), 0);

    if (welsh_powell) {
        std::vector<VERTEX_t> deg(dim, 0);
        for (VERTEX_t u = 0; u < dim; ++u) {
            const uint64_t* row = adj_bits + static_cast<size_t>(u) * words_per_row;
            VERTEX_t d = 0;
            for (size_t w = 0; w < words_per_row; ++w) {
                d += static_cast<VERTEX_t>(std::popcount(row[w]));
            }
            deg[u] = d;
        }
        std::sort(order.begin(), order.end(), [&](VERTEX_t a, VERTEX_t b) {
            return deg[a] > deg[b];
        });
    }

    // 2. Greedy assignment using bit-packed color classes
    std::vector<VERTEX_t> colors(dim, 0);
    std::vector<uint64_t> color_sets; // Grows by words_per_row each time a new color is added
    VERTEX_t num_colors = 0;

    auto has_neighbor_in_color = [&](const uint64_t* row, VERTEX_t c) noexcept -> bool {
        const uint64_t* cset = color_sets.data() + static_cast<size_t>(c) * words_per_row;
        for (size_t w = 0; w < words_per_row; ++w) {
            if ((row[w] & cset[w]) != 0) {
                return true;
            }
        }
        return false;
    };

    for (VERTEX_t idx = 0; idx < dim; ++idx) {
        VERTEX_t v = order[idx];
        const uint64_t* row = adj_bits + static_cast<size_t>(v) * words_per_row;

        VERTEX_t chosen = num_colors;
        for (VERTEX_t c = 0; c < num_colors; ++c) {
            if (!has_neighbor_in_color(row, c)) {
                chosen = c;
                break;
            }
        }

        // Open a new color class if all existing colors conflict
        if (chosen == num_colors) {
            color_sets.resize(static_cast<size_t>(num_colors + 1) * words_per_row, 0ULL);
            ++num_colors;
        }

        // Record vertex v in color class `chosen` and save its color
        color_sets[static_cast<size_t>(chosen) * words_per_row + (v >> 6)] |= (1ULL << (v & 63));
        colors[v] = chosen;
    }

    return {num_colors, std::move(colors)};
}



#ifdef BITPACKED


class Chitally : public tally
{
public:
    Chitally( mrecords* recin ) : tally( recin, "Chit", "Chromatic number of graph using back-tracking algorithm") {}
    LONGINT takemeas( neighborstype* ns, const params& ps) override
    {
        //        if (ps.size() != 0)
        //        {
        //            std::cout << "Wrong number of parameters to Chit\n";
        //        }
        graphtype* g = ns->g;
        auto tmp = new BitGraphColoring(g->am->view.data, g->dim);
        auto res = tmp->chromatic_number();
        delete tmp;
        return res;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};







#else

class Chitally : public tally
{
public:
    Chitally( mrecords* recin ) : tally( recin, "Chit", "Chromatic number of graph using back-tracking algorithm") {}
    LONGINT takemeas( neighborstype* ns, const params& ps) override
    {
//        if (ps.size() != 0)
//        {
//            std::cout << "Wrong number of parameters to Chit\n";
//        }
        graphtype* g = ns->g;
        std::vector<std::vector<VERTEX_t> > graph = convertadjacencymatrix(ns);
        VERTEX_t c = g->dim == 0 ? 0 : 1;
        while (c < g->dim && !graphColoring(graph,c))
            ++c;
        // auto res = graphColoring(convertadjacencymatrix(ns), g->dim);
        return c;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

#endif



// Function to find the chromatic number using the greedy
// coloring algorithm


inline VERTEX_t greedyColoring(const std::vector<std::vector<VERTEX_t>>& graph)
{
    const VERTEX_t n = static_cast<VERTEX_t>(graph.size());
    if (n == 0) {
        return 0;
    }

    std::vector<VERTEX_t> colors(n, EMPTY_VERTEX);
    std::vector<uint8_t> used(n, 0);
    VERTEX_t maxColor = 0;

    for (VERTEX_t v = 0; v < n; ++v) {
        for (VERTEX_t neighbor : graph[v]) {
            if (colors[neighbor] != EMPTY_VERTEX) {
                used[colors[neighbor]] = 1;
            }
        }

        VERTEX_t color = 0;
        while (used[color]) {
            ++color;
        }
        colors[v] = color;
        if (color > maxColor) {
            maxColor = color;
        }

        // Reset only the entries we touched
        for (VERTEX_t neighbor : graph[v]) {
            if (colors[neighbor] != EMPTY_VERTEX) {
                used[colors[neighbor]] = 0;
            }
        }
    }

    return maxColor + 1;
}
/* above replaces the following:
inline VERTEX_t greedyColoring(const std::vector<std::vector<int> >& graph)
{
    if (graph.empty())
        return 0;
    VERTEX_t n = graph.size();
    std::vector<VERTEX_t> colors(n, EMPTY_VERTEX);

    for (VERTEX_t v = 0; v < n; ++v) {
        std::unordered_set<VERTEX_t> usedColors;

        // Check neighbors and mark their colors as used
        for (VERTEX_t neighbor : graph[v]) {
            if (colors[neighbor] != EMPTY_VERTEX) {
                usedColors.insert(colors[neighbor]);
            }
        }

        // Find the smallest available color
        for (VERTEX_t color = 0;; ++color) {
            if (usedColors.find(color)
                == usedColors.end()) {
                colors[v] = color;
                break;
                }
        }
    }

    // Find the maximum color used (chromatic number)
    VERTEX_t chromaticNumber
        = *std::max_element(colors.begin(), colors.end()) + 1;
    return chromaticNumber;
}*/

inline std::vector<VERTEX_t> greedyColoringtuple(const std::vector<std::vector<VERTEX_t> >& graph)
{
    VERTEX_t n = graph.size();
    std::vector<VERTEX_t> colors(n, EMPTY_VERTEX);

    for (VERTEX_t v = 0; v < n; ++v) {
        std::unordered_set<VERTEX_t> usedColors;

        // Check neighbors and mark their colors as used
        for (VERTEX_t neighbor : graph[v]) {
            if (colors[neighbor] != EMPTY_VERTEX) {
                usedColors.insert(colors[neighbor]);
            }
        }

        // Find the smallest available color
        for (VERTEX_t color = 0;; ++color) {
            if (usedColors.find(color)
                == usedColors.end()) {
                colors[v] = color;
                break;
                }
        }
    }

    // Find the maximum color used (chromatic number)
    return colors;
}


#ifdef BITPACKED

class Chigreedytally : public tally
{
public:
    Chigreedytally( mrecords* recin ) : tally( recin, "Chigreedyt", "Chromatic number of graph using greedy algorithm") {}
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        auto [num_colors, vertex_colors] = greedy_bit_coloring(g->am->view.data, g->dim);
        // vertex_colors[v] holds the 0-based color in [0, num_colors - 1]
        return num_colors;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};



class Chiprimetally : public tally
{
public:
    Chiprimetally( mrecords* recin ) : tally( recin, "Chiprimet", "Edge chromatic number of graph using back-tracking algorithm") {}
    LONGINT takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        auto gedge = edgegraph(ns);
        auto nsedge = neighborstype(gedge);
        std::vector<std::vector<VERTEX_t>> graph = convertadjacencymatrix(&nsedge);
        VERTEX_t c = nsedge.dim == 0 ? 0 : 1;

        auto tmp = new BitGraphColoring(gedge->am->view.data, gedge->dim);
        auto res = tmp->chromatic_number();
        delete tmp;
        return res;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class Chiprimegreedytally : public tally
{
public:
    Chiprimegreedytally( mrecords* recin ) : tally( recin, "Chiprimegreedyt", "Edge chromatic number of graph using greedy algorithm") {}
    LONGINT takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        auto gedge = edgegraph(ns);
        auto nsedge = neighborstype(gedge);

        auto [num_colors, vertex_colors] = greedy_bit_coloring(gedge->am->view.data, gedge->dim);
        // vertex_colors[v] holds the 0-based color in [0, num_colors - 1]
        return num_colors;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

#else


class Chigreedytally : public tally
{
public:
    Chigreedytally( mrecords* recin ) : tally( recin, "Chigreedyt", "Chromatic number of graph using greedy algorithm") {}
    LONGINT takemeas(neighborstype* ns, const params& ps) override
    {
        //        if (ps.size() != 0)
        //        {
        //            std::cout << "Wrong number of parameters to Chigreedyt\n";
        //        }
        graphtype* g = ns->g;
        auto res = greedyColoring(convertadjacencymatrix(ns));
        return res;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};


class Chiprimetally : public tally
{
public:
    Chiprimetally( mrecords* recin ) : tally( recin, "Chiprimet", "Edge chromatic number of graph using back-tracking algorithm") {}
    LONGINT takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        auto gedge = edgegraph(ns);
        auto nsedge = neighborstype(gedge);
        nsedge.computeneighborslist();
        std::vector<std::vector<VERTEX_t>> graph = convertadjacencymatrix(&nsedge);
        VERTEX_t c = nsedge.dim == 0 ? 0 : 1;


        while (!graphColoring(graph,c) && c < nsedge.dim)
            ++c;
        // auto res = graphColoring(convertadjacencymatrix(ns), g->dim);
        delete gedge;
        return c;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class Chiprimegreedytally : public tally
{
public:
    Chiprimegreedytally( mrecords* recin ) : tally( recin, "Chiprimegreedyt", "Edge chromatic number of graph using greedy algorithm") {}
    LONGINT takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        auto gedge = edgegraph(ns);
        auto nsedge = neighborstype(gedge);
        nsedge.computeneighborslist();
        std::vector<std::vector<VERTEX_t>> graph = convertadjacencymatrix(&nsedge);
        auto res = greedyColoring(graph);
        delete gedge;
        return res;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};
#endif

class Separatescrit : public crit
// Diestel p. 11
// FORALL (v1 IN A, FORALL (v2 IN B, FORALL (p IN Pathss(v1,v2), p CAP X != Nulls)))
// in the text, X is allowed a mix of edges and vertices
{
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        auto itrA = ps[0]->seti->getitrpos(false);
        auto itrB = ps[1]->seti->getitrpos(false);
        auto itrC = ps[2]->seti->getitrpos(false);
        auto C = static_cast<bool*>(malloc(g->dim * sizeof(bool)));
        memset (C, false, g->dim * sizeof(bool));
        while (!itrC.ended())
            C[itrC.getnext().v.iv] = true;;
        // delete itrC;
        bool res = true;
        while (!itrA.ended() && res)
        {
            VERTEX_t v1 = itrA.getnext().v.iv;
            while (!itrB.ended() && res)
            {
                VERTEX_t v2 = itrB.getnext().v.iv;
                std::vector<std::vector<VERTEX_t>> out {};
                pathsbetweentuples( g, ns, v1, v2, out );
                for (auto p : out)
                {
                    bool found = false;
                    for (auto v : p)
                    {
                        found = found || C[v];
                        if (found)
                            break;
                    }
                    res = res && found;
                    if (!res)
                        break;
                }
            }
            if (res)
                itrB.reset();
        }
        free(C);
        // delete itrA;
        // delete itrB; // C is deleted above
        return res;
    }

    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Separatescrit( mrecords* recin ) : crit( recin, "Separatesc", "Sets A and B separated by set X")
    {
        valms v1;
        v1.t = mtset;
        nps.add_parameter(v1.t, "A");
        valms v2;
        v2.t = mtset;
        nps.add_parameter(v2.t, "B");
        valms v3;
        v3.t = mtset;
        nps.add_parameter(v3.t, "X");
        bindnamedparams();
    }
};

class connvsscrit : public crit
{
    public:
    BOOL_t takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        auto itrA = ps[0]->seti->getitrpos(false);
        auto itrB = ps[1]->seti->getitrpos(false);
        bool res = false;
        while (!itrA.ended() && !res)
        {
            VERTEX_t v1 = itrA.getnext().v.iv;
            while (!itrB.ended() && !res)
            {
                VERTEX_t v2 = itrB.getnext().v.iv;
                res = res || pathsbetweenmin( g, ns, v1, v2, 1);

            }
            if (!res)
                itrB.reset();
        }
        // delete itrA;
        // delete itrB;
        return res;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns, ps);
    }
    connvsscrit( mrecords* recin ) : crit( recin, "connvssc", "Something in set A has a path to set B")
    {
        valms v;
        v.t = mtset;
        nps.add_parameter(v.t, "A");
        nps.add_parameter(v.t, "B");
        bindnamedparams();
    }
};


class connvcrit : public crit
{
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        return pathsbetweenmin( g, ns, ps[0]->v.iv, ps[1]->v.iv, 1);
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    connvcrit( mrecords* recin ) : crit( recin, "connvc", "exists at least one path from a to b")
    {
        valms v;
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "v1");
        nps.add_parameter(v.t, "v2");
        bindnamedparams();
    }
};


class connvusingsetcrit : public crit
{
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps) override
    {
        auto vsitr = ps[2]->seti->getitrpos(false);
        std::vector<VERTEX_t> vs {};
        vs.push_back(ps[0]->v.iv);
        vs.push_back(ps[1]->v.iv);
        while (!vsitr.ended())
            vs.push_back(vsitr.getnext().v.iv);
        auto subns = new neighborstype(findedgesgivenvertexset(ns->g,vs));
        auto res = pathsbetweenmin( subns->g, subns, ps[0]->v.iv, ps[1]->v.iv, 1);
        delete subns;
        // delete vsitr;
        return res;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    connvusingsetcrit( mrecords* recin ) : crit( recin, "connvusingsetc", "exists at least one path from a to b entirely contained in set of vertices")
    {
        valms v;
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "v1");
        nps.add_parameter(v.t, "v2");
        v.t = mtset;
        nps.add_parameter(v.t, "vertices");
        bindnamedparams();
    }
};

class connvusingedgescrit : public crit
{
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps) override
    {
        auto esitr = ps[2]->seti->getitrpos(false);
        std::vector<std::pair<VERTEX_t,VERTEX_t>> es {};
        while (!esitr.ended())
        {
            auto eitr = esitr.getnext().seti->getitrpos(false);
            es.push_back({eitr.getnext().v.iv,eitr.getnext().v.iv});
            // delete eitr;
        }
        auto subns = new neighborstype(findedgesgivenedgeset(ns->g,es));

        // delete esitr;

        auto res = pathsbetweenmin( subns->g, subns, ps[0]->v.iv, ps[1]->v.iv, 1);
        delete subns;
        return res;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    connvusingedgescrit( mrecords* recin ) : crit( recin, "connvusingedgesc", "exists at least one path from a to b entirely contained in set of edges")
    {
        valms v;
        v.t = mtdiscrete;
        nps.add_parameter(v.t, "v1");
        nps.add_parameter(v.t, "v2");
        v.t = mtset;
        nps.add_parameter(v.t, "edges");
        bindnamedparams();
    }
};



class connvscrit : public crit
{
public:
    BOOL_t takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        auto vitr = ps[0]->seti->getitrpos(false);
        auto edgeitr = ps[1]->seti->getitrpos(false);
        auto vertices = static_cast<bool*>(malloc(g->dim * sizeof(bool)));
        memset (vertices, false, g->dim * sizeof(bool));
        while (!vitr.ended())
        {
            const valms& v = vitr.getnext();
            vertices[v.v.iv] = true;
        }
        graphtype* gsub = new graphtype(g->dim);
        // memset (gsub->am, false, g->dim * g->dim * sizeof(bool));
        while (!edgeitr.ended())
        {
            const valms& e = edgeitr.getnext();
            auto eitr = e.seti->getitrpos(false);
            const valms& vv1 = eitr.getnext();
            const valms& vv2 = eitr.getnext();
            VERTEX_t v1 = static_cast<VERTEX_t>(vv1.v.iv);
            VERTEX_t v2 = static_cast<VERTEX_t>(vv2.v.iv);
            if (vertices[v1] && vertices[v2]) // ... or (different functionality) add "&& g->adjacencymatrix[v1*g->dim + v2]"
            {
                gsub->am->view.set_edge(v1,v2);
            }
        }
        // delete vitr;
        // delete edgeitr;
        auto nssub = new neighborstype(gsub);
        // nssub->computeneighborslist();
        bool res = connectedsubsetcount(gsub,nssub,vertices,2) <= 1;
        free(vertices);
        delete gsub;
        delete nssub;
        return res;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    connvscrit( mrecords* recin ) : crit( recin, "connvsc", "Set is connected using given edges")
    {
        valms v;
        v.t = mtset;
        nps.add_parameter(v.t, "vertexset");
        nps.add_parameter(v.t, "edgeset");
        bindnamedparams();
    }
};

inline void squarematrixmultiply( VERTEX_t* out, const VERTEX_t* in1, const VERTEX_t* in2, const VERTEX_t dim )
{

    for (VERTEX_t row = 0; row < dim; ++row)
        for (VERTEX_t col = 0; col < dim; ++col)
        {
            VERTEX_t sum = 0;
            for (VERTEX_t i = 0; i < dim; ++i)
                sum += in1[row * dim + i] * in2[i * dim + col];
            out[row * dim + col] = sum;
        }
}



class conntally : public tally
{ // to deprecate: too slow
public:
    conntally(mrecords* recin) : tally(recin, "connt", "Connected components tally") {}
    LONGINT takemeas( neighborstype* ns, const params& ps ) override {
        graphtype* g = ns->g;
        const VERTEX_t dim = g->dim;
        const VERTEX_t pfactor = dim;
        auto partitions = static_cast<VERTEX_t*>(malloc(dim * pfactor * sizeof(VERTEX_t)));
        if (!partitions)
        {
            std::cout << "Error allocating enough memory in call to verticesconnectedmatrix\n";
            exit(1);
        }
        // for (VERTEX_t i = 0; i < dim; ++i)
        // memcpy(&partitions[i*pfactor],&ns->neighborslist[i*dim],dim*sizeof(vertextype));
        memcpy(partitions,ns->neighborslist,dim*pfactor*sizeof(VERTEX_t));
        auto pindices = static_cast<VERTEX_t*>(malloc(dim * sizeof(VERTEX_t)));
        memcpy(pindices,ns->degrees,dim*sizeof(VERTEX_t));
        verticesconnectedlist( g, ns, partitions, pindices );
        VERTEX_t res = 0;
        for (VERTEX_t i = 0; i < dim; ++i)
            res += pindices[i] > 0;
        free (pindices);
        free (partitions);
        return res;
    }
    LONGINT takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class Connc : public set
{
public:
    Connc( mrecords* recin ) :
        set( recin, "Connc", "Set of connected components") {};
    SETITR_ptr takemeas( neighborstype* ns, const params& ps) override
    {
        graphtype* g = ns->g;
        const VERTEX_t dim = g->dim;

        std::vector<BOOL_t*> outv;

        connectedpartition(g,ns,outv);

        std::vector<valms> res {};
        for (auto elt : outv)
        {
            valms v;
            v.t = mtset;
            auto s = make_setitr<setitrint>(g->dim);
            for (auto i = 0; i < g->dim; i++)
                if (elt[i])
                    s->set(i);
            s->invalidate();
            s->reset();
            v.seti = std::move(s);
            res.push_back(v);
        }
        return make_setitr<setitr>(res);
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};



inline std::vector<std::pair<int,int>> convertadjacencymatrixtoedgepairs( neighborstype* ns )
{
    std::vector<std::pair<int,int>> out {};
    for (int n = 0; n < ns->dim; ++n)
    {
        for (int m = n+1; m < ns->dim; ++m)
        {
            if (ns->g->am->view.get_edge(n,m))
                out.emplace_back(n,m);
        }
    }
    return out;
}



class Lovaszthetameas : public meas
{
public:
    Lovaszthetameas( mrecords* recin ) : meas( recin, "Lovaszthetam", "Lovasz theta number via SDP") {}
    double takemeas( neighborstype* ns, const params& ps) override
    {
        //        if (ps.size() != 0)
        //        {
        //            std::cout << "Wrong number of parameters to Chit\n";
        //        }
        graphtype* g = ns->g;
        std::vector<std::pair<int,int>> graph = convertadjacencymatrixtoedgepairs(ns);
        auto out = compute_lovasz_theta(g->dim, graph);
        return out;
    }
    double takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
};

class nwisecrit : public crit {

public:
    bool combine( bool b1, bool b2 ) {return b1 && b2;}

    BOOL_t takemeas(neighborstype* ns, const params& ps ) override
    {
        auto itr = ps[0]->seti->getitrpos(false);
        std::string op = *ps[1]->v.rv;
        formulaoperator fo = formulaoperator::fomeet;
        bool found = false;
        for (auto o : operatorsmap)
        {
            if (o.first == op)
            {
                found = true;
                fo = o.second;
                break;
            }
        }
          VERTEX_t n = 2;
//        if (found && fo == formulaoperator::fomeet) {
            n = ps[2]->v.iv;
//        } else if (found && fo == formulaoperator::fodisjoint) {
//            n = 2;
//        } else
//            std::cout << "Unknown op '"<< op << "' passed to nwisec\n";
        const int min = ps[3]->v.iv;
        const int max = -min;

        while (!itr.ended()) {
            auto t = itr.getnext().t;
            if (t != mtset && t != mttuple) {
                std::cerr << "nwisec requires set or tuple type set elements; expect segfault\n";
                exit(1);
            }
        }
        EDGE_t sz = itr.parent->totality.size();

        std::vector<size_t> subsets {};
        enumsizedsubsets(0,n,nullptr,0,sz,&subsets);
        const EDGE_t l = subsets.size()/n;

        bool res = true;
        VERTEX_t j = 0;
        while (res && j < l) {
            std::vector< const setitr* > subset {};
            subset.resize(n);
            for (auto i = 0; i < n; i++)
                subset[i] = raw_ptr(itr.parent->totality[subsets[j*n + i]]->seti);
            auto abstractsetops = getsetops( subset );
            if (fo == formulaoperator::fomeet)
                if (max > 0)
                    res = combine( res, abstractsetops->setopscount( max, formulaoperator::founion ) >= max );
                else
                    res = combine( res, abstractsetops->setopscount( min, formulaoperator::fointersection) >= min );
            else
                if (max > 0)
                    res = combine( res, abstractsetops->setopscount( max, formulaoperator::founion ) < max );
                else
                    res = combine( res, abstractsetops->setopscount( min, formulaoperator::fointersection) < min );
            // delete abstractsetops;
            ++j;
        }
        // delete itr;
        return res;
    }
    BOOL_t takemeas( const WORKSPACEINDEX_t idx, const params& ps ) {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    nwisecrit( mrecords* recin ) : crit(recin, "nwisec", "n-wise set op holds/is nonempty") {
        nps.add_parameter(mtset,"set");
        nps.add_parameter(mtstring,"op");
        nps.add_parameter(mtdiscrete,"n");
        nps.add_parameter(mtdiscrete,"min/max");
        bindnamedparams();
    }
};

/*
class pairwisecrit : public nwisecrit
{
public:

    BOOL_t takemeas( neighborstype* ns, const params& ps ) override {
        valms v3;
        valms v4;
        v3.t = mtdiscrete;
        v3.v.iv = 2;
        v4.t = mtdiscrete;
        v4.v.iv = 1;
        ps.push_back(v3);
        ps.push_back(v4);
        nwisecrit::takemeas(ns,params{});
    }

    pairwisecrit( mrecords* recin ) : nwisecrit(recin), crit(recin, "pairwisec", "Pairwise op holds")
    {
        valms v;
        v.t = mtset;
        nps.push_back(std::pair{"set",v});
        valms v2;
        v.t = mtstring;
        nps.push_back(std::pair{"op",v});
        bindnamedparams();
    }

};*/

class toInttally : public tally
{
public: LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
{LONGINT out; mtconverttodiscrete(*ps[0],out); return out;}
    toInttally( mrecords* recin ) : tally(recin, "toInt", "Converts a value to an int value")
{
    nps.add_parameter(mtcontinuous,"input");
    bindnamedparams();
}
};

class toRealmeas : public meas
{
public: double takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
{double out; mtconverttocontinuous(*ps[0],out); return out;}
    toRealmeas( mrecords* recin ) : meas(recin, "toReal", "Converts a value to a real (continuous) value")
{
    nps.add_parameter(mtdiscrete,"input");
    bindnamedparams();
}
};

class toBoolcrit : public crit
{
public: BOOL_t takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
{BOOL_t out; mtconverttobool(*ps[0],out); return out;}
    toBoolcrit( mrecords* recin ) : crit(recin, "toBool", "Converts a value to a boolean value")
{
    nps.add_parameter(mtdiscrete,"input");
    bindnamedparams();
}
};

class roundtally : public tally
{
public: LONGINT takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
{LONGINT out; mtroundtodiscrete(*ps[0],out); return out;}
    roundtally( mrecords* recin ) : tally(recin, "round", "Rounds a value to nearest int")
{
    nps.add_parameter(mtcontinuous,"input");
    bindnamedparams();
}
};



#endif //FLAGCALC_NONSETS_H