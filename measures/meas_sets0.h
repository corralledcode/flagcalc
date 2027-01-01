//
// Created by peter on 2026-12-25.
//
// This is the location for most set and tuple and graph and string typed measures
//

#ifndef FLAGCALC_SETS_H
#define FLAGCALC_SETS_H
#include "meas_nonsets.h"


class Vset : public set
{
public:
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        auto g = ns->g;
        auto itr = make_setitr<setitrint>(g->dim,true);
        // memset(itr->elts,true,(itr->maxint+1)*sizeof(bool));
        return itr;
    }

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Vset( mrecords* recin ) : set(recin,"V", "Graph vertices set") {}
};





#include <cstddef>
#include <cstdint>
#include <cstring>

// Clears all bits (u, v) with v <= u in a row-padded bit adjacency matrix
// (`dim` rows, `wpr` 64-bit words per row), leaving only the strict upper triangle (u < v).
inline void clear_lower_triangle(uint64_t* __restrict data, VERTEX_t dim, size_t wpr) noexcept {
    for (VERTEX_t u = 0; u < dim; ++u) {
        uint64_t* row = data + static_cast<size_t>(u) * wpr;

        const size_t diag_word = static_cast<size_t>(u) >> 6; // u / 64
        const size_t diag_bit  = static_cast<size_t>(u) & 63;  // u % 64

        // 1. Bulk-zero all full 64-bit words strictly left of the diagonal word
        if (diag_word > 0) {
            std::memset(row, 0, diag_word * sizeof(uint64_t));
        }

        // 2. Mask out bits 0..diag_bit (inclusive) in the diagonal word
        if (diag_word < wpr) {
            // Note: if diag_bit == 63, all 64 bits (0..63) in this word are <= u, so set to 0
            row[diag_word] = (diag_bit == 63)
                ? uint64_t{0}
            : (row[diag_word] & (~uint64_t{0} << (diag_bit + 1)));
        }
    }
}







class Eset : public set
{
public:
    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        const VERTEX_t dim = ns->g->dim;
        const size_t nw = ns->g->am->view.words_per_row * dim;
        auto wrapper = make_setitr<setitr2dwrapper>(dim);
        // auto buffer = std::make_unique<uint64_t[]>(nw);
        if (nw > 0) {
            std::memcpy(wrapper->data(), ns->g->am->view.data, nw * sizeof(uint64_t));
        }
        clear_lower_triangle(wrapper->data(), dim, ns->g->am->view.words_per_row);
        wrapper->invalidate();
        wrapper->reset();
        return wrapper;
    }

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Eset( mrecords* recin ) : set(recin,"E", "Graph edges set") {}

};



class Pset : public set
{
    // std::vector<std::shared_ptr<setitr>> todelete {};
public:

    SETITR_ptr takemeas(neighborstype* ns, const params& ps ) override
    {
        auto itr = make_setitr<setitrpowerset>(ps[0]->seti);
        return itr;
    }

    SETITR_ptr takemeas(const WORKSPACEINDEX_t idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Pset( mrecords* recin ) : set(recin,"Ps", "Powerset")
    {
        valms v {};
        v.t = mtset;
        nps.add_parameter(v.t, "set");
        bindnamedparams();
    }
    ~Pset() {
        // for (auto s : todelete)
            // delete s;
    }
};

class idxset : public set
{
public:
    idxset( mrecords* recin ) : set( recin, "idxs", "Index into a set-comprised set")
    {
        valms p1;
        valms p2;
        p1.t = mtset;
        nps.add_parameter(p1.t, "set");
        p2.t = mtdiscrete;
        nps.add_parameter(p2.t, "idx");
        bindnamedparams();
    }
    SETITR_ptr takemeas( const WORKSPACEINDEX_t idx, const params& ps) override
    {
        if (ps[0]->t != mtset && ps[0]->t != mttuple)
        {
            std::cerr << "idxs called with non-set parameter\n";
            return nullptr;
        }
        auto itr = ps[0]->seti->getitrpos(false);
        if (itr.ended())
        {
            std::cerr << "idxs called on empty set\n";
            return nullptr;
        }

        const VERTEX_t steps = ps[1]->v.iv;
        const valms* out = &itr.getnext();
        for (VERTEX_t i = 0; i < steps && !itr.ended(); ++i)
        {
            out = &itr.getnext();
        }

        return out->seti;
    }
};





#endif //FLAGCALC_SETS_H