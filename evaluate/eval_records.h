//
// Created by peterglenn on 7/15/24.
//

#ifndef AMEAS_H
#define AMEAS_H

#define KNMAXCLIQUESIZE 15


// #include "config.h"
#include <cstring>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <deque>

// #include "workspace.h"
// #include "workspace.h"

// #include "ameas.h"

#ifdef FLAGCALCWITHPYTHON
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/embed.h>
#include <pybind11/numpy.h>
class workspace;
namespace py = pybind11;
#endif
#ifdef FLAGCALC_CUDA
#include "../fcCUDAlib/cuda.cuh"
#endif
#include "../graphio.h"
#include "eval_formulaclass.h"
#include "../types/graphs.h"
#include "../measures/meas.h"

class workspace;

class binclass {
public:
    std::string prefix = "";
    int number = -1;
    std::string name;
    void inc()
    {
        number++;
        name = prefix + std::to_string(number);
    }
};


template<typename T>
class eval_records;

template<typename T>
class precords;





struct itn
{
    int round;
    measuretype t;
    int iidx;
    THREADINDEX_t th;
    namedparams nps;
    bool hidden;
};


inline bool operator==(const ams& a1, const ams& a2)
{
    if (a1.t != a2.t)
        return false;
    return a1.a == a2.a;
}


template<typename T>
class eval_records
{
public:
    int sz = 0;
    std::vector<std::unique_ptr<TypedAbstractMeas<T>>> msv {};
    std::vector<T*> res {};
    std::vector<bool*> computed{};
    // std::vector<TypedAbstractMeas<T>*>* msv {};
    unsigned thread_count = std::thread::hardware_concurrency();

    virtual int findliteral( const std::string& sin )
    {
        for (auto i = 0; i < msv.size(); ++i )
            if (msv[i]->shortname == sin)
                return i;
        // std::cout << "Unknown literal " << sin << std::endl;
        // exit(-1);
        return -1;
    }
    /*
    virtual int findms( const TypedAbstractMeas<T>* msin)
    {
        for (auto i = 0; i < msv->size(); ++i)
            if ((*msv)[i] == msin)
                return i;
        return -1;
    }*/


    virtual void setsize(const int szin)
    {
        for (VERTEX_t i = 0; i < res.size(); ++i)
            free (res[i]);
        for (VERTEX_t i = 0; i < computed.size(); ++i)
            free (computed[i]);
        res.resize( msv.size());
        computed.resize(msv.size());
        sz = szin;
        for (VERTEX_t i = 0; i < msv.size(); ++i)
        {
            res[i] = static_cast<T*>(malloc(sz * sizeof(T)));
            computed[i] = static_cast<bool*>(malloc(sz * sizeof(bool)));
            for (VERTEX_t j = 0; j < sz; ++j)
                computed[i][j] = false;
        }
    }

    virtual  T& fetch( const WORKSPACEINDEX_t idx, const int iidx )
    {
        if (idx >= sz)
            throw std::out_of_range("Error in records: out of range");
        if (!computed[iidx][idx])
        {
            res[iidx][idx] = msv[iidx]->takemeas(idx);
            computed[iidx][idx] = true;
        }
        return res[iidx][idx];
    }

    eval_records()  {}

    ~eval_records()
    {
        for (VERTEX_t i = 0; i < res.size(); ++i)
            free (res[i]);
        for (VERTEX_t i = 0; i < computed.size(); ++i)
            free (computed[i]);
        res.clear();
        computed.clear();
        // msv.clear();
        // delete temp;
        // for (auto m : *msv)
            // delete m;
        // delete msv;
        // msv = nullptr;
    }

};

template<typename T>
class precords : public eval_records<T>
{
    bool allocated = false;
public:
    std::vector<std::unique_ptr<AbstractMeas>> pmsv {};
    struct Sres
    {
//        int* i; // params i
        std::unique_ptr<bool[]> b; // computed
        std::unique_ptr<T[]> r; // data
        // bool* b;
        // T* r;
    };

    std::vector<EDGE_t> maxplookup;
    VERTEX_t blocksize = 100;
    // params** plookup {};
    std::vector<std::vector<params>> plookup;
    std::vector<Sres> pres {};


    // std::vector<std::map<params,int>> plookup {};
    // std::vector<std::map<int,T*>> pres {};
    // std::vector<std::map<int,bool*>> pcomputed {};

    int findliteral( const std::string& sin ) override
    {
        for (auto i = 0; i < pmsv.size(); ++i )
            if (pmsv[i]->shortname == sin)
                return i;
        if (pmsv.size() == 0) {
            std::cout << "Unknown literal " << sin << std::endl;
            exit(-1);
        }
        return 0;
    }
    /*
    virtual int findms( const TypedAbstractMeas<T>* pamin)
    {
        for (auto i = 0; i < pmsv.size(); ++i)
            if (pmsv[i].get() == pamin)
                return i;
        return -1;
    }
*/
    int s;

    void setsize(const int szin) override
    {

        if (allocated)
            cleanup();
        this->sz = szin;
        s = pmsv.size();
        if (s != 0 && szin != 0) {
            // plookup = static_cast<params**>(malloc(s * szin * sizeof(params*)));
            plookup.assign(s * szin, std::vector<params>(blocksize));
            // pres = static_cast<Sres*>(malloc(s * blocksize * sizeof(Sres)));
            pres.resize(s*blocksize);
            // maxplookup.resize(s*szin);
            maxplookup.assign(s*szin,0);
            // maxplookup = static_cast<EDGE_t*>(malloc(s * szin * sizeof(EDGE_t)));
            // memset(maxplookup,0,s*szin*sizeof(EDGE_t));
            for (VERTEX_t i = 0; i < s; ++i)
            {
                // for (VERTEX_t j = 0; j < szin; ++j) {
                    // plookup[i*szin+j] = new params[blocksize];
                    //(params*)malloc(blocksize*sizeof(params));
                // }
                if (pmsv[i]->npssz > 0)
                {
                    for (int k = 0; k < blocksize; ++k)
                    {
                        pres[i*blocksize+k].b = std::make_unique<bool[]>(szin); //static_cast<bool*>(malloc(szin * sizeof(bool)));
                        pres[i*blocksize+k].r = std::make_unique<T[]>(szin); // static_cast<T*>(malloc(szin * sizeof(T)));
                        for (auto l = 0; l < szin; ++l)
                            pres[i*blocksize+k].b[l] = false;
                    }
                } else
                {
                    pres[i*blocksize].b = std::make_unique<bool[]>(szin); // static_cast<bool*>(malloc(szin * sizeof(bool)));
                    pres[i*blocksize].r = std::make_unique<T[]>(szin); // static_cast<T*>(malloc(szin * sizeof(T)));
                    for (auto l = 0; l < szin; ++l)
                        pres[i*blocksize].b[l] = false;
                    // for (auto k = 1; k < blocksize; ++k)
                    // {
                        // pres[i*blocksize+k].b = nullptr;
                        // pres[i*blocksize+k].r = nullptr;
                    // } // this crashes if this for loop is left out
                }
            }
            allocated = true;
        }
        eval_records<T>::setsize(szin);


    }

    void cleanup() {
        if (allocated) {
             allocated = false;
             for (VERTEX_t i = 0; i < s; ++i) {
                 // for (VERTEX_t j = 0; j < this->sz; ++j) {
                     // delete[] plookup[i*this->sz+j];
                 // }
                 // using smart pointers below
                 // if (pmsv[i]->npssz > 0) { // could need same treatment as s above
                     // for (int k = 0; k < blocksize; ++k) {
                         // delete[] pres[i*blocksize+k].b;
                         // delete[] pres[i*blocksize+k].r;
                     // }
                 // } else {
                     // delete[] pres[i*blocksize].b;
                     // delete[] pres[i*blocksize].r;
                 // }

             }
             // std::free(plookup);
             // plookup = nullptr;
                plookup.clear();
             pres.clear();
             // std::free(pres);
             maxplookup.clear();
         }
    }


    void setblocksize( const int iidx, const VERTEX_t newblocksize )
    {

        // add ability to copy existing data to the new blocks...

    }

    T& fetch(const WORKSPACEINDEX_t idx, const int iidx ) override
    {
        params ps;
        ps.clear();
        return this->fetch(idx,iidx,ps);
    }



    /////////////////////////////////////////////////////////////////////////////////////////







































    virtual T& fetch( const WORKSPACEINDEX_t idx, const int iidx, const params& ps )
    {

        EDGE_t i = 0;
        bool found = false;
        const EDGE_t s = pmsv.size();
        const EDGE_t szin = this->sz;
        if (ps.size() > 0)
            for (i=1; !found && (i <= maxplookup[iidx * szin + idx]); ++i)
                found = found || (plookup[iidx*szin + idx][i] == ps);
        else
        {
            i = 0;
            found = true;
        }

        if (i > 0)
        {
            if (!found)
            {
                i = (maxplookup[iidx * szin + idx])++;
                if (i >= blocksize)
                {
                    std::cout << "Increase block size\n";
                    T res;
                    return res;
                }
                // plookup[iidx*szin + idx]->resize(i+1);
                // plookup[iidx*szin + idx][i] = ps;
                auto typedMeas = static_cast<TypedAbstractMeas<T>*>(raw_ptr(this->pmsv[iidx]));
                pres[iidx*blocksize + i].r[idx] = typedMeas->takemeas(idx,ps);
                pres[iidx*blocksize + i].b[idx] = true;
            }
            if (found)
            {
                if (!pres[iidx*blocksize + i].b[idx])
                {
                    auto typedMeas = static_cast<TypedAbstractMeas<T>*>(raw_ptr(this->pmsv[iidx]));
                    pres[iidx*blocksize + i].r[idx] = typedMeas->takemeas(idx,ps);
                    pres[iidx*blocksize + i].b[idx] = true;
                }

            }
            return pres[iidx*blocksize + i].r[idx];

        } else
        {
            if (!pres[iidx*blocksize].b[idx])
            {
                auto typedMeas = static_cast<TypedAbstractMeas<T>*>(raw_ptr(this->pmsv[iidx]));
                pres[iidx*blocksize+0].r[idx] = typedMeas->takemeas(idx,ps);
                pres[iidx*blocksize+0].b[idx] = true;
            }
            return pres[iidx*blocksize].r[idx];

        }
    }

    precords() : eval_records<T>() {}

    virtual ~precords()
    {
        cleanup();
        pmsv.clear();
    }

};



class evalmformula : public evalformula
{
private:
    struct alignas(64) ThreadValmsPool {
        std::deque<valms> pool {};
    };

    mutable std::vector<ThreadValmsPool> eval_pools {1}; // Default 1 pool so thread 0 works out of the box

public:
    void init_eval_pools(size_t max_threads) const {
        const size_t needed = (max_threads > 0) ? max_threads : 1;
        if (eval_pools.size() < needed) {
            eval_pools.resize(needed);
        }
    }

    valms& alloc_valms(THREADINDEX_t threadnumber, measuretype type, bool owns_ptrs = true) const {
        assert(static_cast<size_t>(threadnumber) < eval_pools.size()
               && "threadnumber out of bounds; call init_eval_pools(tc) before spawning threads");
        valms& slot = eval_pools[threadnumber].pool.emplace_back();
        slot.t = type;
        slot.owns_ptrs = owns_ptrs;
        return slot;
    }

    // Convenience overload for single-threaded callers
    valms& alloc_valms(measuretype type, bool owns_ptrs = true) const {
        return alloc_valms(0, type, owns_ptrs);
    }

    void clear_pool(THREADINDEX_t threadnumber) const {
        if (static_cast<size_t>(threadnumber) < eval_pools.size()) {
            eval_pools[threadnumber].pool.clear();
        }
    }

    void clear_all_pools() const {
        for (auto& entry : eval_pools) {
            entry.pool.clear();
        }
    }



protected:
    // mutable std::deque<valms> eval_pool {};

    void quantifiermultipleadvance( formulaclass &fc, std::vector<itrpos*> &supersetpos, int &k, std::vector<std::pair<std::string,valms>> &context, std::vector<int> &i, std::vector<std::pair<int,int>> &a );
    int partitionforsort( std::vector<int> &arr, int start, int end, formulaclass* fc, namedparams& context, std::vector<valms>* v, const THREADINDEX_t threadnumber );
    void quickSort( std::vector<int> &arr, int start, int end, formulaclass* fc, namedparams& context, std::vector<valms>* v, const THREADINDEX_t threadnumber );

public:

    // valms& replace_value(size_t idx, measuretype type = measuretype::mtuncast) {
        // valms& slot = alloc_valms(type); // Appends new mutable valms to valms_pool
        // eval_poo[idx].second = &slot;      // Points params[idx] to the new valms (valid C++!)
        // return slot;
    // }


    // valms& alloc_valms(measuretype type, bool owns_seti = true) const {
        // valms& slot = eval_pool.emplace_back();
        // slot.t = type;
        // slot.owns_ptrs = owns_seti;
        // return slot;
    // }

    // void clear_pool() const {
        // eval_pool.clear();
    // }

    WORKSPACEINDEX_t idx = EMPTY_WORKSPACEINDEX;
    neighborstype* ns {};
    mrecords* rec;
    THREADINDEX_t threadnumber = 0;

    const valms* evalbin(const std::vector<const valms*>& ps, THREADINDEX_t threadnumber) override;
    const valms* evalpslit( const int l, namedparams& nps, neighborstype* subgraph, params& ps, THREADINDEX_t threadnumber) override;
    const valms* eval( formulaclass& fc, namedparams& context, const THREADINDEX_t threadnumber = 0) override;
    const valms* evalinternal( formulaclass& fc, namedparams& context, const THREADINDEX_t threadnumber );
    void threadevalcriterion(formulaclass* fc, formulaclass* criterion, namedparams* context, bool* c, valms* res, const THREADINDEX_t threadnumber);
    void threadeval(formulaclass* fc, namedparams& context, valms* res, const THREADINDEX_t threadnumber);
    void partitionmerge( formulaclass* fc, namedparams* context, WORKSPACEINDEX_t contextidxA, WORKSPACEINDEX_t contextidxB,
        std::vector<std::vector<valms>>* v1, std::vector<std::vector<valms>>* v2, std::vector<std::pair<VERTEX_t,VERTEX_t>>* a, const THREADINDEX_t threadnumber );
#ifdef FLAGCALC_CUDA
    void childCUDAspawnwithcriterion(formulaclass& fc, namedparams& context, bool* &crit, CUDAvalms* &out, unsigned int& sz, const THREADINDEX_t threadnumber );
#endif
    void threadrelationalcomputevectorportion(formulaclass* fc, namedparams* context, namedparams* vector,
    bool* boolvector, bool* computedvector, const WORKSPACEINDEX_t sz, const WORKSPACEINDEX_t idx, const WORKSPACEINDEX_t startidx, const WORKSPACEINDEX_t stopidx,
    quantifiermanager* qm, const THREADINDEX_t threadnumber );
    void threadrelationalcomputevector(formulaclass* fc, namedparams* context, namedparams* vector, bool* boolvector,
        bool* computedvector, const WORKSPACEINDEX_t sz, const WORKSPACEINDEX_t idx, bool* changed, quantifiermanager* qm, const THREADINDEX_t threadnumber );
    // void threadrelationalsymmetryclosure(bool* outmatrix, bool* computedmatrix, bool* changed, const int offset, const int start, const int sz  );
    void threadrelationaltransitiveclosure(bool* outmatrix, bool* computedrows, bool* computedmatrix,
        const WORKSPACEINDEX_t startidx, const WORKSPACEINDEX_t stopidx, const WORKSPACEINDEX_t pointer, WORKSPACEINDEX_t offset, const WORKSPACEINDEX_t sz  );
    THREADINDEX_t setthreadcountforeval( const THREADINDEX_t in );

    evalmformula( mrecords* recin, const WORKSPACEINDEX_t in );
    evalmformula( mrecords* recin, neighborstype* nsin );
    ~evalmformula() {}

};


template<typename T>
class thrrecords : public precords<T>
{
protected:
    mutable std::vector<std::deque<evalmformula>> evalformulae {};
public:

    evalmformula& alloc_emf(mrecords* rec, const WORKSPACEINDEX_t idxin)
    {
        evalmformula& slot = evalformulae[idxin].emplace_back(rec, idxin);
        return slot;
    }

    void clear_emf() const
    {
        evalformulae.clear();
    }


    void setsize(const int szin) override
    {
        clear_emf();
        precords<T>::setsize(szin);
        evalformulae.resize(szin);
    }


    std::atomic<size_t> completed{0};
    std::atomic<bool> cancel_requested{false};

    void reset_progress() noexcept {
        completed.store(0, std::memory_order_relaxed);
        cancel_requested.store(false, std::memory_order_relaxed);
    }

    bool is_cancelled() const noexcept {
        return cancel_requested.load(std::memory_order_relaxed);
    }

    virtual void threadfetch( const WORKSPACEINDEX_t startidx, const WORKSPACEINDEX_t stopidx, const int iidx, const params& ps);
    virtual void threadfetchpartial( WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx, const int iidx, const params& ps,
        const std::vector<BOOL_t>* todo);




// T& fetch(const WORKSPACEINDEX_t idx, const int iidx, const params& ps) override
// {
//     const size_t cell = static_cast<size_t>(iidx) * this->sz + idx;
//     EDGE_t slot = 0;
//     bool found = false;
//
//     if (!ps.empty()) {
//         const EDGE_t max_slot = this->maxplookup[cell];
//         for (EDGE_t k = 1; k <= max_slot; ++k) {
//             if (this->plookup[cell][k] == ps) {
//                 slot = k;
//                 found = true;
//                 break; // Keep `slot` at the matching index (do not ++k past it!)
//             }
//         }
//     } else {
//         slot = 0;
//         found = true;
//     }
//
//     if (slot > 0) {
//         if (!found) {
//             slot = this->maxplookup[cell]++;
//             if (slot >= this->blocksize) {
//                 std::cerr << "Increase block size\n";
//                 static T fallback{};
//                 return fallback;
//             }
//             this->plookup[cell][slot] = ps;
//             auto* typedMeas = static_cast<TypedAbstractMeas<T>*>(raw_ptr(this->pmsv[iidx]));
//             this->pres[static_cast<size_t>(iidx) * this->blocksize + slot].r[idx] = typedMeas->takemeas(idx, ps);
//             this->pres[static_cast<size_t>(iidx) * this->blocksize + slot].b[idx] = 1;
//         } else if (!this->pres[static_cast<size_t>(iidx) * this->blocksize + slot].b[idx]) {
//             auto* typedMeas = static_cast<TypedAbstractMeas<T>*>(raw_ptr(this->pmsv[iidx]));
//             this->pres[static_cast<size_t>(iidx) * this->blocksize + slot].r[idx] = typedMeas->takemeas(idx, ps);
//             this->pres[static_cast<size_t>(iidx) * this->blocksize + slot].b[idx] = 1;
//         }
//         return this->pres[static_cast<size_t>(iidx) * this->blocksize + slot].r[idx];
//     } else {
//         const size_t base = static_cast<size_t>(iidx) * this->blocksize;
//         if (!this->pres[base].b[idx]) {
//             auto* typedMeas = static_cast<TypedAbstractMeas<T>*>(raw_ptr(this->pmsv[iidx]));
//             this->pres[base].r[idx] = typedMeas->takemeas(idx, ps);
//             this->pres[base].b[idx] = 1;
//         }
//         return this->pres[base].r[idx];
//     }
// }

// Batch-evaluates fetch(idx, iidx, ps) across all workspace indices 0 .. sz - 1 in parallel
// with live progress reporting and Ctrl+C early termination.
// bool fetch_all(const int iidx, const params& ps)
// {
//     return runthreads_impl(*this, this->sz, [&](WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx) {
//         constexpr size_t BATCH_SIZE = 16; // Small batch size since takemeas (e.g. kconnc) is heavy
//         size_t local_done = 0;
//
//         for (WORKSPACEINDEX_t idx = startidx; idx < stopidx; ++idx) {
//             (void)fetch(idx, iidx, ps);
//
//             if (++local_done == BATCH_SIZE) {
//                 completed.fetch_add(local_done, std::memory_order_relaxed);
//                 local_done = 0;
//
//                 if (is_cancelled()) {
//                     return; // Exit worker early on Ctrl+C
//                 }
//             }
//         }
//
//         if (local_done > 0) {
//             completed.fetch_add(local_done, std::memory_order_relaxed);
//         }
//     });
// }






};


template<typename T>
void thrrecords<T>::threadfetch(WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx,
                                const int iidx, const params& ps)
{
    constexpr size_t BATCH_SIZE = 64;
    size_t local_done = 0;

    for (WORKSPACEINDEX_t idx = startidx; idx < stopidx; ++idx) {
        (void)this->fetch(idx, iidx, ps);

        if (++local_done == BATCH_SIZE) {
            completed.fetch_add(local_done, std::memory_order_relaxed);
            local_done = 0;

            if (is_cancelled()) {
                return; // Exit worker thread early
            }
        }
    }

    if (local_done > 0) {
        completed.fetch_add(local_done, std::memory_order_relaxed);
    }
}



template<typename T>
void thrrecords<T>::threadfetchpartial(WORKSPACEINDEX_t startidx, WORKSPACEINDEX_t stopidx,
                                       const int iidx, const params& ps,
                                       const std::vector<BOOL_t>* todo)
{
    constexpr size_t BATCH_SIZE = 64;
    size_t local_done = 0;

    for (WORKSPACEINDEX_t idx = startidx; idx < stopidx; ++idx) {
        if (todo && !(*todo)[idx]) {
            continue; // Skip items not marked todo
        }
        (void)this->fetch(idx, iidx, ps);

        if (++local_done == BATCH_SIZE) {
            completed.fetch_add(local_done, std::memory_order_relaxed);
            local_done = 0;

            if (is_cancelled()) {
                return; // Exit worker thread early
            }
        }
    }

    if (local_done > 0) {
        completed.fetch_add(local_done, std::memory_order_relaxed);
    }
}



class mrecords
{
    // mutable std::deque<evalmformula> evalformulae;
public:


    valms& alloc_valms(const WORKSPACEINDEX_t idxin, measuretype type, bool owns_seti = true) const {
        valms& slot = eval_pool[idxin].emplace_back();
        slot.t = type;
        slot.owns_ptrs = owns_seti;
        return slot;
    }

    void clear_pool() const {
        eval_pool.clear();
    }

    // evalmformula& alloc_emf(WORKSPACEINDEX_t idxin)
    // {
        // evalmformula& slot = evalformulae.emplace_back(this, idxin);
        // return slot;
    // }

    // void clear_emf() const
    // {
        // evalformulae.clear();
    // }

    // void init_eval_pools(size_t max_threads) {
        // eval_pools.resize(max_threads > 0 ? max_threads : 1);
    // }

    // valms& alloc_valms(THREADINDEX_t threadnumber, measuretype type = measuretype::mtuncast) const {
        // assert(static_cast<size_t>(threadnumber) < eval_pools.size() && "threadnumber out of bounds; call init_eval_pools()");
        // valms& slot = eval_pools[threadnumber].emplace_back();
        // slot.t = type;
        // return slot;
    // }
    // void clear_pool(THREADINDEX_t threadnumber) const {
        // if (static_cast<size_t>(threadnumber) < eval_pools.size()) {
            // eval_pools[threadnumber].clear();
        // }
    // }
    // void clear_all_pools() const {
        // for (auto& pool : eval_pools) {
            // pool.clear();
        // }
    // }


    WORKSPACEINDEX_t sz = 0;
    int msz = 0;
    THREADINDEX_t thread_count = std::thread::hardware_concurrency();
    workspace* _ws;
    std::vector<graphtype*>* gptrs;
    std::vector<neighborstype*>* nsptrs;

    thrrecords<BOOL_t> boolrecs;
    thrrecords<LONGINT> intrecs;
    thrrecords<double> doublerecs;
    thrrecords<SETITR_ptr> setrecs;
    thrrecords<SETITR_ptr> tuplerecs;
    thrrecords<std::string*> stringrecs;
    thrrecords<neighborstype*> graphrecs;
    thrrecords<valms> uncastrecs;
    std::map<int,std::pair<measuretype,int>> m;
    // std::vector<evalmformula*> efv {};
    std::vector<std::vector<valms*>> literals {};
    std::vector<SETITR_ptr> duplicatedSmartPtr {};

    mutable std::vector<std::deque<valms>> eval_pool {};


    // Helper to allocate a setitr and return a non-owning raw pointer
    template <typename T, typename... Args>
    T* makeSetitr(Args&&... args) {
        auto ptr = std::make_unique<T>(std::forward<Args>(args)...);
        T* raw = raw_ptr(ptr);
        setrecs.res.push_back(std::move(ptr));
        return raw;
    }

    // Call this only when all itrpos objects from the current phase are done
    void clearSetitrArena() {
        setrecs.res.clear();
    }

    std::vector<itn*> iter;

    // std::vector<evalmformula*> npsefv {};

    // void addef( evalmformula* efin )
    // {
    // npsefv.push_back( efin );
    // }

    void addliteralvalueb( const int iidx, const WORKSPACEINDEX_t idx, bool v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx]->t = mtbool;
        literals[iidx][idx]->v.bv = v;
    }
    void addliteralvaluei( const int iidx, const WORKSPACEINDEX_t idx, LONGINT v )
    {
        if (iidx >= msz)
            setmsize(iidx+1);
        literals[iidx][idx]->t = mtdiscrete;
        literals[iidx][idx]->v.iv = v;
    }
    void addliteralvalued( const int iidx, const WORKSPACEINDEX_t idx, double v )
    {
        if (iidx >= msz)
            setmsize(iidx+1);
        literals[iidx][idx]->t = mtcontinuous;
        literals[iidx][idx]->v.dv = v;
    }
    void addliteralvalues( const int iidx, const WORKSPACEINDEX_t idx, SETITR_ptr v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx]->t = mtset;
        literals[iidx][idx]->seti = std::move(v);

        /* convoluted hasty fix for THREADED PARTITION, now superseded
        auto i = v->getitrpos(false);
        while (!i->ended())
            i->getnext();
        std::vector<valms> tot {};
        auto w = new setitr(v->totality);
        literals[iidx][idx]->seti = w;
        // delete i; */
    }
    void addliteralvaluet( const int iidx, const WORKSPACEINDEX_t idx, SETITR_ptr v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx]->t = mttuple;
        literals[iidx][idx]->seti = std::move(v);
    }
    void addliteralvaluer( const int iidx, const WORKSPACEINDEX_t idx, std::string* v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx]->t = mtstring;
        literals[iidx][idx]->v.rv = v;
    }
    void addliteralvalueg( const int iidx, const WORKSPACEINDEX_t idx, neighborstype* v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx]->t = mtgraph;
        literals[iidx][idx]->v.nsv = v;
    }
    void addliteralvalueu( const int iidx, const WORKSPACEINDEX_t idx, valms v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx]->t = mtuncast;
        valms* vptr = new valms();
        *vptr = v;
        literals[iidx][idx]->uv = vptr;
    }



    int maxm()
    {
        int mx = -1;
        for (auto p : m)
            mx = p.first > mx ? p.first : mx;
        return mx;
    }
    void addm( const int i, measuretype t, int j )
    {
        m[i] = {t,j};
    }

    std::map<measuretype,std::vector<std::unique_ptr<AbstractMeas>>*> pmsvMap =
    {
        {mtbool,&boolrecs.pmsv},
        {mtdiscrete,&intrecs.pmsv},
        {mtcontinuous,&doublerecs.pmsv},
        {mtset, &setrecs.pmsv},
        {mttuple,&tuplerecs.pmsv},
        {mtstring,&stringrecs.pmsv},
        {mtgraph,&graphrecs.pmsv},
        {mtuncast,&uncastrecs.pmsv}
    };

    // template <typename T>
    // void assign( std::shared_ptr<TypedAbstractMeas<T>> pmsv, ams& res )
    // {
    //     res.a = pmsv;
    // }
    //

    ams lookup(const int i)
    {
        ams res;
        res.t = m[i].first;
        res.a = raw_ptr((*pmsvMap.at(res.t))[m[i].second]);
        return res;
    }

    int intlookup(const int i)
    {
        return m[i].second;
    }

    void setsize(const WORKSPACEINDEX_t szin)
    {
        sz = szin;
        boolrecs.setsize(sz);
        intrecs.setsize(sz);
        doublerecs.setsize(sz);
        setrecs.setsize(sz);
        tuplerecs.setsize(sz);
        stringrecs.setsize(sz);
        graphrecs.setsize(sz);
        uncastrecs.setsize(sz);
        // for (auto& deque_slot : eval_pool) { // non-owning eval_pool. now handled with owns_seti
            // for (valms& v : deque_slot) {
                // v.seti = nullptr;
            // }
            // deque_slot.clear();
        // }
        eval_pool.resize(sz);
        // efv.resize(sz);
        // for (WORKSPACEINDEX_t i = 0; i < sz; ++i)
            // efv[i] = new evalmformula(this, i);
    }

    void setmsize( const int mszin )
    {
        int oldsz = literals.size();
        if (oldsz < mszin)
        {
            literals.resize(mszin);
            for (VERTEX_t i = oldsz; i < mszin; ++i )
            {
                // literals[i].resize(sz); valms*)malloc(sz * sizeof(valms));
                literals[i].resize(sz);
                for (VERTEX_t j = 0; j < sz; ++j)
                {
                    literals[i][j] = &alloc_valms(0,mtbool, false);
                    // literals[i][j]->t = mtbool; // a workaround to deciphering why there are gaps in iidx (search "resi->iidx =" for the source)
                    // that is, to alleviate concerns about cloning nested setitrs accidentally by random t=mtset etc
                }
            }
        }
        msz = mszin;
    }

    virtual void clear() {
        // for (size_t i = 0; i < sz; ++i)
            // delete efv[i];


        // efv.clear();
        // for (size_t i = 0; i < msz; ++i)
        {
            // for (size_t j = 0; j < literals[i].size(); ++j)
            // {
                // if (literals[i][j].seti)
                    // destroy_setitr(literals[i][j].seti);
            // }
            // literals[i].clear();
        }
        // literals.clear();
        for (VERTEX_t i = 0; i < setrecs.res.size(); ++i)
            destroy_setitr(*setrecs.res[i]);
        setrecs.res.clear();
        for (VERTEX_t i = 0; i < tuplerecs.res.size(); ++i)
            destroy_setitr(*tuplerecs.res[i]);
        tuplerecs.res.clear();
        // ...
        setsize(0);
        setmsize(0);
        m.clear();
    }

    ~mrecords()
    {
        clear();
    }
};







inline evalmformula::evalmformula( mrecords* recin, const WORKSPACEINDEX_t idxin )
: evalformula(), rec{recin}, idx{idxin}
{
    ns = (*recin->nsptrs)[idx];
    thread_count = rec->thread_count;
}
inline evalmformula::evalmformula( mrecords* recin, neighborstype* nsin ) : evalformula(), rec{recin}, ns{nsin}
{
    thread_count = rec->thread_count;
}

inline THREADINDEX_t evalmformula::setthreadcountforeval( const THREADINDEX_t in )
{
    if (threadcountforeval != 1)
    {
        // std::cout << "THREADED is used more than once; only one will pertain\n";
        return 1;
        // exit(1);
    }
    threadcountforeval = in;
    auto literalszero = literals[0];
    literals.resize( in );
    literals[0] = literalszero;
    for (VERTEX_t i = 1; i < in; i++)
    {
        literals[i] = literalszero;
        for (VERTEX_t j = 0; j < literalszero.size(); ++j)
        {
            if (literalszero[j]->t == mtset || literalszero[j]->t == mttuple)
            {
                // keep the smart pointer from going out of scope too soon
                // auto sp = literalszero[j].seti->clone();
                // rec->duplicatedSmartPtr.push_back(literalszero[j].seti->clone());

                // get the raw pointer safely if a function requires it

                literals[i][j] = literalszero[j];
                // literals[i][j].seti = std::move(rec->duplicatedSmartPtr.back());
                // literals[i][j].owns_seti = false;
            }
        }
    }
    // clear_all_pools();
    init_eval_pools(threadcountforeval);
    return in;
}


inline const valms* evalmformula::evalpslit( const int l, namedparams& context, neighborstype* subgraph, params& ps,
    THREADINDEX_t threadnumber)
{
    ams a = rec->lookup(l);

    namedparams tmpps {};

    tmpps = a.a->nps;
/*
    switch (a.t)
    {
    case mtbool:
        tmpps = a.a->nps;
        break;
    case mtdiscrete:
        tmpps = a.a->nps;
        break;
    case mtcontinuous:
        tmpps = a.a->nps;
        break;
    case mtset:
        tmpps = a.a->nps;
        break;
    case mttuple:
        tmpps = a.a->nps;
        break;
    case mtgraph:
        tmpps = a.a->nps;
        break;
    case mtstring:
        tmpps = a.a->nps;
        break;
    case mtuncast:
        tmpps = a.a->nps;
        break;
    }
*/
//    if (psin.size() != tmpps.size())
//        std::cout << "ps l == " << l << ", psin.size == " << psin.size() << ", tmpps.size() == " << tmpps.size() << std::endl;

    // std::vector<valms> converted_ps(tmpps.size());

    for (size_t i = 0; i < tmpps.size(); ++i)
    {
        if (!ps[i] || !tmpps[i].second) {
            continue;
        }
        valms& vout = alloc_valms(threadnumber,tmpps[i].second->t,false);
        // converted_ps[i].t = tmpps[i].second->t;
        mtconverttype1(*ps[i],vout);
        // mtconverttype1(*ps[i], converted_ps[i]);
        // ps[i] = &converted_ps[i];
        ps[i] = &vout;
    }
    valms& r = alloc_valms(threadnumber,a.t, false);
    if (subgraph)
    {
        switch (r.t)
        {

        case measuretype::mtbool: r.v.bv = dynamic_cast<crit*>(a.a)->takemeas(subgraph,context,ps);
            return &r;
        case measuretype::mtdiscrete: r.v.iv = dynamic_cast<tally*>(a.a)->takemeas(subgraph,context,ps);
            return &r;
        case measuretype::mtcontinuous: r.v.dv = dynamic_cast<meas*>(a.a)->takemeas(subgraph,context,ps);
            return &r;
        case measuretype::mtset: r.seti = dynamic_cast<set*>(a.a)->takemeas(subgraph,context,ps);
            return &r;
        case measuretype::mttuple: r.seti = dynamic_cast<set*>(a.a)->takemeas(subgraph,context,ps);
            return &r;
        case measuretype::mtstring: r.v.rv = dynamic_cast<strmeas*>(a.a)->takemeas(subgraph,context,ps);
            return &r;
        case measuretype::mtgraph: r.v.nsv = dynamic_cast<gmeas*>(a.a)->takemeas(subgraph,context,ps);
            return &r;
        case measuretype::mtuncast:
                valms* vptr = new valms();
                *vptr = dynamic_cast<uncastmeas*>(a.a)->takemeas(subgraph,context,ps);
                r.uv = vptr;
            return &r;
        }

    }

    if (idx != EMPTY_WORKSPACEINDEX)
        switch (r.t)
        {

        case measuretype::mtbool: r.v.bv = dynamic_cast<crit*>(a.a)->takemeas(idx,context,ps);
            return &r;
        case measuretype::mtdiscrete: r.v.iv = dynamic_cast<tally*>(a.a)->takemeas(idx,context,ps);
            return &r;
        case measuretype::mtcontinuous: r.v.dv = dynamic_cast<meas*>(a.a)->takemeas(idx,context,ps);
            return &r;
        case measuretype::mtset: r.seti = dynamic_cast<set*>(a.a)->takemeas(idx,context,ps);
            return &r;
        case measuretype::mttuple: r.seti = dynamic_cast<set*>(a.a)->takemeas(idx,context,ps);
            return &r;
        case measuretype::mtstring: r.v.rv = dynamic_cast<strmeas*>(a.a)->takemeas(idx,context,ps);
            return &r;
        case measuretype::mtgraph: r.v.nsv = dynamic_cast<gmeas*>(a.a)->takemeas(idx,context,ps);
            return &r;
        case measuretype::mtuncast:
            valms* vptr = new valms();
            *vptr = dynamic_cast<uncastmeas*>(a.a)->takemeas(idx,context,ps);
            r.uv = vptr;
            return &r;
        }
    switch (r.t)
    {

        case measuretype::mtbool: r.v.bv = dynamic_cast<crit*>(a.a)->takemeas(ns,context,ps);
            return &r;
        case measuretype::mtdiscrete: r.v.iv = dynamic_cast<tally*>(a.a)->takemeas(ns,context,ps);
            return &r;
        case measuretype::mtcontinuous: r.v.dv = dynamic_cast<meas*>(a.a)->takemeas(ns,context,ps);
            return &r;
        case measuretype::mtset: r.seti = dynamic_cast<set*>(a.a)->takemeas(ns,context,ps);
            return &r;
        case measuretype::mttuple: r.seti = dynamic_cast<set*>(a.a)->takemeas(ns,context,ps);
            return &r;
        case measuretype::mtstring: r.v.rv = dynamic_cast<strmeas*>(a.a)->takemeas(ns,context,ps);
            return &r;
        case measuretype::mtgraph: r.v.nsv = dynamic_cast<gmeas*>(a.a)->takemeas(ns,context,ps);
            return &r;
        case measuretype::mtuncast:
            valms* vptr = new valms();
            *vptr = dynamic_cast<uncastmeas*>(a.a)->takemeas(ns,context,ps);
            r.uv = vptr;
            return &r;
    }

}

inline bool istuplezero( itrpos& tuplein )
{
    bool iszero = true;
    while (iszero && !tuplein.ended())
    {
        auto v = tuplein.getnext();
        switch (v.t)
        {
        case measuretype::mtbool: iszero = iszero && !v.v.bv; break;
        case measuretype::mtdiscrete: iszero = iszero && v.v.iv == 0; break;
        case measuretype::mtcontinuous: iszero = iszero && abs(v.v.dv) <= ABSCUTOFF; break;
        case measuretype::mtset: iszero = iszero && v.seti->getsize() == 0; break;
        case measuretype::mttuple:
            {
                auto itr = v.seti->getitrpos(false);
                iszero = iszero && istuplezero(itr);
                // delete itr;
                break;
            }
        case measuretype::mtstring:
            {
                return v.v.rv->size() > 0;
            }
        case measuretype::mtgraph:
            {
                return v.v.nsv->g->dim > 0;
            }
        }
    }
    return iszero;

}






#ifdef FLAGCALCWITHPYTHON


using mtflatvarianttype = std::variant<bool,LONGINT,double>;

inline mtflatvarianttype translatemttopython( const valms& v ) {
    mtflatvarianttype out;
    if (v.t == mtuncast)
        return translatemttopython(*v.uv);
    switch (v.t) {
        case mtbool: {
            out = v.v.bv;
            break;
        }
        case mtdiscrete: {
            out = v.v.iv;
            break;
        }
        case mtcontinuous: {
            out = v.v.dv;
            break;
        }
        default: {
            out = 0.0;
        }
    }
    return out;
}

inline py::list translatesetitrtopython( SETITR_ptr s ) {
    py::list out {};
    auto pos = s->getitrpos(false);
    while (!pos.ended()) {
        auto v = pos.getnext();
        while (v.t == mtuncast)
            v = *v.uv;
        switch (v.t) {
            case mtset:
            case mttuple: {
                out.append ( translatesetitrtopython(std::move(v.seti)));
                break;
            }
            default: {
                out.append(translatemttopython(v) );
                break;
            }
        }
    }
    // delete pos;
    return out;
}

inline py::object callpythonmethod( neighborstype* ns, const params& ps, const py::object& m, const namedparams& nps, const namedparams& ips, const std::string& methodname ) {
    /* if (PyGILState_Check()) {
        std::cout << "The current C++ thread holds the GIL." << std::endl;
    } else {
        std::cout << "The current C++ thread does NOT hold the GIL." << std::endl;
    } */

    // py::gil_scoped_release release;

    auto dim = ns->dim;
    // random internet code that helped diag a bug:
    // std::cout << "The GIL state is " << PyGILState_Check() <<std::endl;
    // PyGILState_Ensure(); // this line prevents crashing
    // py::gil_scoped_acquire thisCrashes; // this crashes when calling PyEval_GetBuiltins

    // Acquire the GIL before interacting with the Python object (func)
    py::object result;
    py::gil_scoped_acquire acquire;
    try {

        // way to avoid the overhead of calculating this each time?

        py::dict kwargs {};
        for (auto ip : ips.params) {
            if (ip.first == "adjmatrix") {
                py::array_t<bool> array({dim,dim});
                py::buffer_info buf = array.request();
                bool* ptr = static_cast<bool*>(buf.ptr);
                memcpy(ptr,ns->g->am,dim*dim*sizeof(bool));
                kwargs["adjmatrix"] = array;
            } else if (ip.first == "dim") {
                kwargs["dim"] = dim;
            } else if (ip.first == "Edges") {
                auto edges = graphedges(ns->g);
                int sz = edges.size();
                py::array_t<VERTEX_t> array({sz,2});
                py::buffer_info buf = array.request();
                VERTEX_t* ptr = static_cast<VERTEX_t*>(buf.ptr);
                int j = 0;
                for (auto e : edges) {
                    ptr[2*j] = e.first;
                    ptr[2*j++ + 1] = e.second;
                }
                kwargs["Edges"] = array;
            } else if (ip.first == "Nonedges") {
                auto nonedges = graphnonedges(ns->g);
                int sz = nonedges.size();
                py::array_t<VERTEX_t> array({sz,2});
                py::buffer_info buf = array.request();
                VERTEX_t* ptr = static_cast<VERTEX_t*>(buf.ptr);
                int j = 0;
                for (auto e : nonedges) {
                    ptr[2*j] = e.first;
                    ptr[2*j++ + 1] = e.second;
                }
                kwargs["Nonedges"] = array;
            } else if (ip.first == "Neighborslist") {
                py::array_t<VERTEX_t> array( {dim,dim});
                py::buffer_info buf = array.request();
                VERTEX_t* ptr = static_cast<VERTEX_t*>(buf.ptr);
                memcpy(ptr,ns->neighborslist,dim*dim*sizeof(VERTEX_t));
                kwargs["Neighborslist"] = array;
            } else if (ip.first == "Nonneighborslist") {
                py::array_t<VERTEX_t> array({dim,dim});
                py::buffer_info buf = array.request();
                VERTEX_t* ptr = static_cast<VERTEX_t*>(buf.ptr);
                memcpy(ptr,ns->nonneighborslist,dim*dim);
                kwargs["Nonneighborslist"] = array;
            } else if (ip.first == "degrees") {
                py::array_t<VERTEX_t> array(dim);
                py::buffer_info buf = array.request();
                int* ptr = static_cast<int*>(buf.ptr);
                memcpy(ptr,ns->degrees,dim*sizeof(int));
                kwargs["degrees"] = array;
            } else if (ip.first == "maxdegree") {
                kwargs["maxdegree"] = ns->maxdegree;
            }
        }

        int i = 0;

        for (auto a : ps) {
            const char* s = nps[i].first.c_str();
            while (a->t == mtuncast)
                a = a->uv;
            if (a->t == mtset || a->t == mttuple)
                kwargs[s] = translatesetitrtopython(std::move(a->seti));
            else
                kwargs[s] = translatemttopython(*a);
            i++;
        }
        // for (auto a : kwargs)
            // std::cout << a.first << " : " << a.second << std::endl;
        result = m.attr(methodname.c_str())(**kwargs);
    } catch (const py::error_already_set& e) {
        // Handle exceptions
        std::cerr << "Error in Python trying to run with GIL\n";
    }
    // GIL is released when 'acquire' goes out of scope
    return result;
}


inline valms pyrestovalms(py::handle a);
inline SETITR_ptr pyarraytosetitr(py::array r) {
    std::vector<valms> res {};
    for (auto a : r) {
        valms v;
        v = pyrestovalms(a);
        res.push_back(v);
    }
    return make_setitr<setitr>(res);

}
inline valms pyrestovalms(py::handle a) {
    valms v;
    py::type obj_type = py::type::of(a);
    // std::cout << "returned set component type: " << static_cast<std::string>(py::str(obj_type.attr("__name__")));
    auto types = static_cast<std::string>(py::str(obj_type.attr("__name__")));
    if (types == "int64" || types == "int32" || types == "int") {
        v.t = mtdiscrete;
        v.v.iv = a.cast<VERTEX_t>();
    } else if (types == "float64" || types == "float") {
        v.t = mtcontinuous;
        v.v.dv = a.cast<double>();
    } else if (types == "list" || types == "ndarray") {
        v.t = mttuple;
        v.seti = pyarraytosetitr(a.cast<py::list>());
    } else if (types == "set") {
        v.t = mtset;
        v.seti = pyarraytosetitr(a.cast<py::list>());
    } else if (types == "bool_" || types == "bool") {
        v.t = mtbool;
        v.v.bv = a.cast<bool>();
    } else {
        std::cerr << "Unknown type returned in set from Python method call: type \"" << types << "\"\n";
        v.t = mtbool;
        v.v.bv = 0;
    }
    return v;
}



class pythonuncastmeas : public uncastmeas {
public:
    const std::string methodname;
    py::object m;
    namedparams ips;
    valms takemeas( neighborstype* ns, const params& ps ) override {
        auto result = callpythonmethod(ns,ps,m,nps,ips,methodname);
        valms v;
        v = pyrestovalms(result);
        return v;
    }
    valms takemeas( const WORKSPACEINDEX_t idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    pythonuncastmeas( mrecords* recin, py::object& m_in, const namedparams& npsin, const namedparams& ipsin, const std::string& methodnamein, const std::string shortnamein = "" )
        : uncastmeas( recin,  shortnamein == "" ? "pm" : shortnamein, "Python method " + methodnamein ),
        m{m_in}, ips{ipsin}, methodname{methodnamein} {
        nps = npsin;
    }
    ~pythonuncastmeas() {}
};

#endif








#endif //AMEAS_H
