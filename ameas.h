//
// Created by peterglenn on 7/15/24.
//

#ifndef AMEAS_H
#define AMEAS_H

#define KNMAXCLIQUESIZE 15


// #include "config.h"
#include <cstring>
#include <functional>
#include <stdexcept>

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
#include "cuda.cuh"
#endif
#include "graphio.h"
#include "math.h"
#include "graphs.h"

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
class records;

template<typename T>
class precords;

class mrecords; // multiple types of precords

class crit;
class meas;
class tally;
class set;
class strmeas;
class gmeas;
class uncastmeas;

template<typename T>
class ameas
{
protected:
    mrecords* rec {};
public:
    const std::string shortname {};
    const std::string name {};

    virtual T takemeas(neighborstype* ns)
    {
        std::cout << "Error: abstract virtual ancestor method invoked (i)\n";
        T res;
        return res;
    }
    virtual T takemeas(const int idx)
    {
        std::cout << "Error: abstract virtual ancestor method invoked (ii)\n";
        T res;
        return res;
    }
    ameas( mrecords* recin , const std::string shortnamein, const std::string namein)
        : rec{recin}, shortname{shortnamein}, name{namein} {};

};

union amptrs {
    crit* cs;
    meas* ms;
    tally* ts;
    set* ss;
    set* os; // ordered set aka tuple
    strmeas* rs;
    gmeas* gs;
    uncastmeas* uc;
};

struct ams
{
    measuretype t;
    amptrs a;
};


struct itn
{
    int round;
    measuretype t;
    int iidx;
    namedparams nps;
    bool hidden;
};


inline bool operator==(const ams& a1, const ams& a2)
{
    if (a1.t != a2.t)
        return false;

    switch (a1.t) {
        case measuretype::mtcontinuous:
            return a1.a.ms == a2.a.ms;
        case measuretype::mtdiscrete:
            return a1.a.ts == a2.a.ts;
        case measuretype::mtbool:
            return a1.a.cs == a2.a.cs;
        case measuretype::mtset:
            return false;
            // return a1.a.ss == a2.a.ss;
        case measuretype::mtstring:
            return a1.a.rs == a2.a.rs;
    }
}




struct iters
{
    ams a;
    int round;
    bool hidden;
};



template<typename T>
class pameas : public ameas<T>
{
public:
    namedparams nps {};
    int npssz = 0;
    std::vector<int> npreferences {};

    void listmeasure( std::ostream* _os ) {
        *_os << "\t\t\"" << this->shortname << "\": " << this->name;
        if (nps.size() > 0)
            *_os << ": takes ";
        bool first = true;
        for (auto ps : nps) {
            if (!first)
                *_os << ", ";
            first = false;
            *_os << "\"" << ps.first << "\" (" << measuretypenames[ps.second.t] << ")";
        }
        *_os << "\n";
    }

    void bindnamedparams()
    {
        npreferences.resize(this->nps.size());
        int i = 0;
        for (auto np : nps)
        {
            npreferences[i] = i;
            ++i;
        }
        npssz = nps.size();
    }
    virtual std::string getname()
    {
        return this->name;
    }
    T takemeas(const int idx) override
    {
        namedparams npstemp {};
        params pstemp {};
        return this->takemeas(idx, npstemp, pstemp);
    }
    T takemeas(neighborstype* ns) override
    {
        namedparams npstemp {};
        params pstemp {};
        return this->takemeas(ns, npstemp, pstemp);
    }
    virtual T takemeas( const int idx, const params& ps ) {
        if (nps.empty())
            return takemeas(idx);
        namedparams npstemp {};
        return takemeas(idx,npstemp,ps);
    }
    virtual T takemeas( neighborstype* ns, const params& ps ) {
        if (nps.empty())
            return takemeas(ns);
        namedparams npstemp {};
        return takemeas(ns,npstemp,ps);
    }
    virtual T takemeas( neighborstype* ns, namedparams& context, const params& ps )
    {
        return takemeas(ns,ps);
    }
    virtual T takemeas( const int idx, namedparams& context, const params& ps )
    {
        return takemeas(idx,ps);
    }
    virtual T takemeas( neighborstype* ns, namedparams& context ) {
        std::cout << "Error abstract ancestor class takemeas called, name is " << this->shortname << ": " << this->name << " (i)\n";
        return {};
    }
    virtual T takemeas( const int idx, namedparams& context ) {
        std::cout << "Error abstract ancestor class takemeas called, name is " << this->shortname << ": " << this->name << " (ii)\n";
        return {};
    }

    pameas( mrecords* recin , std::string shortnamein, std::string namein)
        : ameas<T>(recin, shortnamein,namein)
    {}
};

class meas : public pameas<double>
{
public:
    meas( mrecords* recin , const std::string shortnamein, const std::string name)
        : pameas<double>(recin,  shortnamein, name) {}
};

class crit : public pameas<bool>
{
public:
    bool negated = false;

    std::string getname() override
    {
        return (negated ? "NOT " : "") + name;
    }
    crit( mrecords* recin , const std::string shortnamein, const std::string name)
        : pameas<bool>(recin,  shortnamein, name) {}
};

class tally : public pameas<int>
{
public:
    tally( mrecords* recin , const std::string shortnamein, const std::string name)
        : pameas<int>(recin,  shortnamein, name) {}
};

class set : public pameas<setitr*>
{
public:
    set( mrecords* recin , const std::string shortnamein, const std::string namein)
        : pameas<setitr*>( recin, shortnamein, namein ) {}
    set() : pameas<setitr*>( nullptr, "_abst", "_abstract (error)" ) {};
};

class strmeas : public pameas<std::string*>
{
public:
    strmeas( mrecords* recin , const std::string shortnamein, const std::string namein)
        : pameas<std::string*>( recin, shortnamein, namein ) {}
    strmeas() : pameas<std::string*>( nullptr, "_abst", "_abstract (error)" ) {};
};

class gmeas : public pameas<neighborstype*>
{
public:
    gmeas( mrecords* recin , const std::string shortnamein, const std::string name)
        : pameas<neighborstype*>(recin,  shortnamein, name) {}
};

class uncastmeas : public pameas<valms> {
    public:
    uncastmeas( mrecords* recin , const std::string shortnamein, const std::string name)
        : pameas<valms>(recin,  shortnamein, name) {}
    uncastmeas() : pameas<valms>(nullptr, "_abst", "_abstract (error)" ) {};
};

template<typename T>
class records
{
public:
    int sz = 0;
    std::vector<T*> res {};
    std::vector<bool*> computed{};
    std::vector<ameas<T>*>* msv {};
    unsigned thread_count = std::thread::hardware_concurrency();

    virtual int findliteral( const std::string& sin )
    {
        for (auto i = 0; i < msv->size(); ++i )
            if ((*msv)[i]->shortname == sin)
                return i;
        // std::cout << "Unknown literal " << sin << std::endl;
        // exit(-1);
        return -1;
    }
    virtual int findms( const ameas<T>* msin)
    {
        for (auto i = 0; i < msv->size(); ++i)
            if ((*msv)[i] == msin)
                return i;
        return -1;
    }


    virtual void setsize(const int szin)
    {
        for (int i = 0; i < res.size(); ++i)
            delete res[i];
        for (int i = 0; i < computed.size(); ++i)
            delete computed[i];
        res.resize( msv->size());
        computed.resize(msv->size());
        sz = szin;
        for (int i = 0; i < msv->size(); ++i)
        {
            res[i] = (T*)malloc(sz *sizeof(T));
            computed[i] = (bool*)malloc(sz*sizeof(bool));
            for (int j = 0; j < sz; ++j)
                computed[i][j] = false;
        }
    }

    virtual T fetch( const int idx, const int iidx )
    {
        if (idx >= sz)
            throw std::out_of_range("Error in records: out of range");
        if (!computed[iidx][idx])
        {
            res[iidx][idx] = (*msv)[iidx]->takemeas(idx);
            computed[iidx][idx] = true;
        }
        return res[iidx][idx];
    }

    records() : msv{new std::vector<ameas<T>*>} {
        msv->clear();
    }

    ~records()
    {
        for (int i = 0; i < res.size(); ++i)
            delete res[i];
        for (int i = 0; i < computed.size(); ++i)
            delete computed[i];
        res.clear();
        computed.clear();
        // delete temp;
        // for (auto m : *msv)
            // delete m;
        // delete msv;
        // msv = nullptr;
    }

};

template<typename T>
class precords : public records<T>
{
    bool allocated = false;
public:
    struct Sres
    {
//        int* i; // params i
        bool* b; // computed
        T* r; // data
    };

    int* maxplookup;
    int blocksize = 100;
    params** plookup;
    Sres* pres = nullptr;


    // std::vector<std::map<params,int>> plookup {};
    // std::vector<std::map<int,T*>> pres {};
    // std::vector<std::map<int,bool*>> pcomputed {};
    std::vector<pameas<T>*>* pmsv {};

    int findliteral( const std::string& sin ) override
    {
        for (auto i = 0; i < pmsv->size(); ++i )
            if ((*pmsv)[i]->shortname == sin)
                return i;
        if (pmsv->size() == 0) {
            std::cout << "Unknown literal " << sin << std::endl;
            exit(-1);
        }
        return 0;
    }
    virtual int findms( const pameas<T>* pamin)
    {
        for (auto i = 0; i < pmsv->size(); ++i)
            if ((*pmsv)[i] == pamin)
                return i;
        return -1;
    }

    int s;

    void setsize(const int szin) override
    {

        if (allocated)
            cleanup();
        this->sz = szin;
        s = pmsv->size();
        if (s != 0 && szin != 0) {
            plookup = (params**)malloc(s*szin*sizeof(params*));
            pres = (Sres*)malloc(s*blocksize*sizeof(Sres));
            maxplookup = (int*)malloc(s*szin*sizeof(int));
            memset(maxplookup,0,s*szin*sizeof(int));
            for (int i = 0; i < s; ++i)
            {
                for (int j = 0; j < szin; ++j) {
                    plookup[i*szin+j] = new params[blocksize];
                    //(params*)malloc(blocksize*sizeof(params));
                }
                if ((*pmsv)[i]->npssz > 0)
                {
                    for (int k = 0; k < blocksize; ++k)
                    {
                        pres[i*blocksize+k].b = (bool*)malloc(szin*sizeof(bool));
                        pres[i*blocksize+k].r = (T*)malloc(szin*sizeof(T));
                        memset(pres[i*blocksize+k].b,false,szin*sizeof(bool));
                    }
                } else
                {
                    pres[i*blocksize].b = (bool*)malloc(szin*sizeof(bool));
                    pres[i*blocksize].r = (T*)malloc(szin*sizeof(T));
                    memset(pres[i*blocksize].b,false,szin*sizeof(bool));
                }
            }
            allocated = true;
        }
        records<T>::setsize(szin);

    }


    void setblocksize( const int iidx, const int newblocksize )
    {

        // add ability to copy existing data to the new blocks...

    }

    virtual T fetch(const int idx, const int iidx )
    {
        params ps;
        ps.clear();
        return this->fetch(idx,iidx,ps);
    }
    virtual T fetch( const int idx, const int iidx, const params& ps)
    {

        int i = 0;
        bool found = false;
        const int s = pmsv->size();
        const int szin = this->sz;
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
                plookup[iidx*szin + idx]->resize(i+1);
                plookup[iidx*szin + idx][i] = ps;
                pres[iidx*blocksize + i].r[idx] = (*this->pmsv)[iidx]->takemeas(idx,ps);
                pres[iidx*blocksize + i].b[idx] = true;
            }
            if (found)
            {
                if (!pres[iidx*blocksize + i].b[idx])
                {
                    pres[iidx*blocksize + i].r[idx] = (*this->pmsv)[iidx]->takemeas(idx,ps);
                    pres[iidx*blocksize + i].b[idx] = true;
                }

            }
            return pres[iidx*blocksize + i].r[idx];

        } else
        {
            if (!pres[iidx*blocksize].b[idx])
            {
                pres[iidx*blocksize].r[idx] = (*this->pmsv)[iidx]->takemeas(idx,ps);
                pres[iidx*blocksize].b[idx] = true;
            }
            return pres[iidx*blocksize].r[idx];

        }
    }

    precords() : records<T>(), pmsv{new std::vector<pameas<T>*>} {}

    virtual void cleanup() {
        if (allocated) {
            allocated = false;
            for (int i = 0; i < s; ++i) {
                for (int j = 0; j < this->sz; ++j) {
                    delete[] plookup[i*this->sz+j];
                }
                if ((*pmsv)[i]->npssz > 0) { // could need same treatment as s above
                    for (int k = 0; k < blocksize; ++k) {
                        delete pres[i*blocksize+k].b;
                        delete pres[i*blocksize+k].r;
                    }
                } else {
                    delete pres[i*blocksize].b;
                    delete pres[i*blocksize].r;
                }
            }
            std::free(plookup);
            std::free(pres);
            std::free(maxplookup);
        }
    }

    ~precords()
    {
        cleanup();
        delete pmsv;
        // pmsv = nullptr;

        // delete [] plookup;
        // for (int s = 0; s < pmsv->size(); ++s)
        // {
            // for (int j = 0; j < blocksize; ++j) {
                // delete pres[s*blocksize + j].b;
                // delete pres[s*blocksize + j].r;
            // }
            // for (int m = 0; m < this->sz; ++m)
            // {
                // delete plookup[s*this->sz + m];
            // }
        // }
        // delete pres;
        // delete plookup;

        // plookup = {};
        // pres = {};
        //maxplookup = 0;
        // for (auto m : *pmsv)
            // delete m;
        // delete pmsv;
        // msv = nullptr;
    }

};

template<typename T>
class thrrecords : public precords<T>
{
public:

    virtual void threadfetch( const int startidx, const int stopidx, const int iidx, const params& ps )
    {
        for (int i = startidx; i < stopidx; ++i)
        {
            this->fetch( i, iidx, ps);
        }
    }

    virtual void threadfetchpartial( const int startidx, const int stopidx, const int iidx, const params& ps,
        std::vector<bool>* todo)
    {
        for (int i = startidx; i < stopidx; ++i)
            if ((*todo)[i])
                this->fetch( i, iidx, ps);
    }
};


class evalmformula : public evalformula
{
    void quantifiermultipleadvance( formulaclass &fc, std::vector<itrpos*> &supersetpos, int &k, std::vector<std::pair<std::string,valms>> &context, std::vector<int> &i, std::vector<std::pair<int,int>> &a );
    int partitionforsort( std::vector<int> &arr, int start, int end, formulaclass* fc, namedparams& context, std::vector<valms>* v, const int threadnumber );
    void quickSort( std::vector<int> &arr, int start, int end, formulaclass* fc, namedparams& context, std::vector<valms>* v, const int threadnumber );

public:

    int idx = -1;
    neighborstype* ns {};
    mrecords* rec;

    valms evalbin( params& ps ) override;
    valms evalpslit( const int l, namedparams& nps, neighborstype* subgraph, params& ps ) override;
    valms eval( formulaclass& fc, namedparams& context, const int threadnumber = 0) override;
    valms evalinternal( formulaclass& fc, namedparams& context, const int threadnumber );
    void threadevalcriterion(formulaclass* fc, formulaclass* criterion, namedparams* context, bool* c, valms* res, const int threadnumber);
    void threadeval(formulaclass* fc, namedparams* context, valms* res, const int threadnumber);
    void partitionmerge( formulaclass* fc, namedparams* context, int contextidxA, int contextidxB,
        std::vector<std::vector<valms>>* v1, std::vector<std::vector<valms>>* v2, std::vector<std::pair<int,int>>* a, const int threadnumber );
#ifdef FLAGCALC_CUDA
    void childCUDAspawnwithcriterion(formulaclass& fc, namedparams& context, bool* &crit, CUDAvalms* &out, unsigned int& sz, const int threadnumber );
#endif
    void threadrelationalcomputevectorportion(formulaclass* fc, namedparams* context, namedparams* vector,
    bool* boolvector, bool* computedvector, const int sz, const int idx, const int startidx, const int stopidx,
    quantifiermanager* qm, const int threadnumber );
    void threadrelationalcomputevector(formulaclass* fc, namedparams* context, namedparams* vector, bool* boolvector,
        bool* computedvector, const int sz, const int idx, bool* changed, quantifiermanager* qm, const int threadnumber );
    // void threadrelationalsymmetryclosure(bool* outmatrix, bool* computedmatrix, bool* changed, const int offset, const int start, const int sz  );
    void threadrelationaltransitiveclosure(bool* outmatrix, bool* computedrows, bool* computedmatrix,
        const int startidx, const int stopidx, const int pointer, int offset, const int sz  );
    int setthreadcountforeval( const int in );


    evalmformula( mrecords* recin, const int idxin );
    evalmformula( mrecords* recin, neighborstype* nsin );
    ~evalmformula() {}
};

class mrecords
{
public:
    int sz = 0;
    int msz = 0;
    unsigned thread_count = std::thread::hardware_concurrency();
    workspace* _ws;
    std::vector<graphtype*>* gptrs;
    std::vector<neighborstype*>* nsptrs;
    thrrecords<bool> boolrecs;
    thrrecords<int> intrecs;
    thrrecords<double> doublerecs;
    thrrecords<setitr*> setrecs;
    thrrecords<setitr*> tuplerecs;
    thrrecords<std::string*> stringrecs;
    thrrecords<neighborstype*> graphrecs;
    thrrecords<valms> uncastrecs;
    std::map<int,std::pair<measuretype,int>> m;
    std::vector<evalmformula*> efv {};
    std::vector<valms*> literals {};
    std::vector<std::unique_ptr<setitr>> duplicatedSmartPtr {};

    // std::vector<evalmformula*> npsefv {};

    // void addef( evalmformula* efin )
    // {
        // npsefv.push_back( efin );
    // }

    void addliteralvalueb( const int iidx, const int idx, bool v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx].t = mtbool;
        literals[iidx][idx].v.bv = v;
    }
    void addliteralvaluei( const int iidx, const int idx, int v )
    {
        if (iidx >= msz)
            setmsize(iidx+1);
        literals[iidx][idx].t = mtdiscrete;
        literals[iidx][idx].v.iv = v;
    }
    void addliteralvalued( const int iidx, const int idx, double v )
    {
        if (iidx >= msz)
            setmsize(iidx+1);
        literals[iidx][idx].t = mtcontinuous;
        literals[iidx][idx].v.dv = v;
    }
    void addliteralvalues( const int iidx, const int idx, setitr* v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx].t = mtset;
        literals[iidx][idx].seti = v;
        v->usecount++;

        /* convoluted hasty fix for THREADED PARTITION, now superseded
        auto i = v->getitrpos(false);
        while (!i->ended())
            i->getnext();
        std::vector<valms> tot {};
        auto w = new setitrmodeone(v->totality);
        literals[iidx][idx].seti = w;
        // delete i;
        w->usecount++;*/
    }
    void addliteralvaluet( const int iidx, const int idx, setitr* v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx].t = mttuple;
        literals[iidx][idx].seti = v;
        v->usecount++;
    }
    void addliteralvaluer( const int iidx, const int idx, std::string* v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx].t = mtstring;
        literals[iidx][idx].v.rv = v;
    }
    void addliteralvalueg( const int iidx, const int idx, neighborstype* v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx].t = mtgraph;
        literals[iidx][idx].v.nsv = v;
    }
    void addliteralvalueu( const int iidx, const int idx, valms v )
    {
        if (iidx >= msz)
            setmsize(iidx + 1);
        literals[iidx][idx].t = mtuncast;
        valms* vptr = new valms();
        *vptr = v;
        literals[iidx][idx].uv = vptr;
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

    ams lookup(const int i)
    {
        ams res;
        res.t = m[i].first;
        switch (res.t)
        {
        case measuretype::mtbool:
            res.a.cs = (crit*)(*boolrecs.pmsv)[m[i].second];
            return res;
        case measuretype::mtcontinuous:
            res.a.ms = (meas*)(*doublerecs.pmsv)[m[i].second];
            return res;
        case measuretype::mtdiscrete:
            res.a.ts = (tally*)(*intrecs.pmsv)[m[i].second];
            return res;
        case measuretype::mtset:
            res.a.ss = (set*)(*setrecs.pmsv)[m[i].second];
            return res;
        case measuretype::mttuple:
            res.a.os = (set*)(*tuplerecs.pmsv)[m[i].second];
            return res;
        case measuretype::mtstring:
            res.a.rs = (strmeas*)(*stringrecs.pmsv)[m[i].second];
            return res;
        case measuretype::mtgraph:
            res.a.gs = (gmeas*)(*graphrecs.pmsv)[m[i].second];
            return res;
        case measuretype::mtuncast:
            res.a.uc = (uncastmeas*)(*uncastrecs.pmsv)[m[i].second];
            return res;
        }
    }

    int intlookup(const int i)
    {
        return m[i].second;
    }

    void setsize(const int szin)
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
        efv.resize(sz);
        for (int i = 0; i < sz; ++i)
            efv[i] = new evalmformula(this, i);
    }

    void setmsize( const int mszin )
    {
        int oldsz = literals.size();
        if (oldsz < mszin)
        {
            literals.resize(mszin);
            for (int i = oldsz; i < mszin; ++i )
            {
                literals[i] = (valms*)malloc(sz * sizeof(valms));
                for (int j = 0; j < sz; ++j)
                    literals[i][j].t = mtbool; // a workaround to deciphering why there are gaps in iidx (search "resi->iidx =" for the source)
                                                // that is, to alleviate concerns about cloning nested setitrs accidentally by random t=mtset etc
            }
        }
        msz = mszin;
    }

    virtual void clear() {
        for (int i = 0; i < sz; ++i)
            delete efv[i];
        efv.clear();
        for (int i = 0; i < msz; ++i)
            delete literals[i];
        literals.clear();
        // for (int i = 0; i < setrecs.res.size(); ++i)
            // delete setrecs.res[i];
        // setrecs.res.clear();
        // for (int i = 0; i < tuplerecs.res.size(); ++i)
            // delete tuplerecs.res[i];
        // tuplerecs.res.clear();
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

/*
inline mrecords* duperec( const mrecords* recin )
{
    auto res = new mrecords();
    res->sz = recin->sz;
    res->msz = recin->msz;
    res->thread_count = recin->thread_count;
    res->gptrs = recin->gptrs;
    res->nsptrs = recin->nsptrs;
    res->boolrecs = recin->boolrecs;
    res->intrecs = recin->intrecs;
    res->doublerecs = recin->doublerecs;
    res->setrecs.res = {};
    for (auto s : recin->setrecs.res)
    {
        auto news = new setitr();
        news->totality = (*s)->totality;
        res->setrecs.res.push_back(&news);
    }
    res->tuplerecs.res = {};
    for (auto p : recin->tuplerecs.res)
    {
        auto newp = new setitr();
        newp->totality = (*p)->totality;
        res->tuplerecs.res.push_back(&newp);
    }
    res->stringrecs = recin->stringrecs;
    res->graphrecs = recin->graphrecs;
    res->uncastrecs = recin->uncastrecs;
    res->m = recin->m;
    res->efv = recin->efv;
    res->literals = recin->literals;

} */




inline evalmformula::evalmformula( mrecords* recin, const int idxin ) : evalformula(), rec{recin}, idx{idxin}
{
    ns = (*recin->nsptrs)[idx];
    thread_count = rec->thread_count;
}
inline evalmformula::evalmformula( mrecords* recin, neighborstype* nsin ) : evalformula(), rec{recin}, ns{nsin}
{
    thread_count = rec->thread_count;
}

inline int evalmformula::setthreadcountforeval( const int in )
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
    for (int i = 1; i < in; i++)
    {
        literals[i] = literalszero;
        for (int j = 0; j < literalszero.size(); ++j)
        {
            if (literalszero[j].t == mtset || literalszero[j].t == mttuple)
            {
                // keep the smart pointer from going out of scope too soon
                // auto sp = literalszero[j].seti->clone();
                rec->duplicatedSmartPtr.push_back(literalszero[j].seti->clone());

                // get the raw pointer safely if a function requires it
                literals[i][j].seti = rec->duplicatedSmartPtr.back().get();
            }
        }
    }
    return in;
}


inline valms evalmformula::evalpslit( const int l, namedparams& context, neighborstype* subgraph, params& ps )
{
    ams a = rec->lookup(l);

    namedparams tmpps {};

    switch (a.t)
    {
    case mtbool:
        tmpps = a.a.cs->nps;
        break;
    case mtdiscrete:
        tmpps = a.a.ts->nps;
        break;
    case mtcontinuous:
        tmpps = a.a.ms->nps;
        break;
    case mtset:
        tmpps = a.a.ss->nps;
        break;
    case mttuple:
        tmpps = a.a.os->nps;
        break;
    case mtgraph:
        tmpps = a.a.gs->nps;
        break;
    case mtstring:
        tmpps = a.a.rs->nps;
        break;
    case mtuncast:
        tmpps = a.a.uc->nps;
        break;
    }

//    if (psin.size() != tmpps.size())
//        std::cout << "ps l == " << l << ", psin.size == " << psin.size() << ", tmpps.size() == " << tmpps.size() << std::endl;

    for (int i = 0; i < tmpps.size(); ++i)
    {
        valms tempps = tmpps[i].second;
        mtconverttype1(ps[i],tempps);
        ps[i] = tempps;
    }

    valms r;
    r.t = a.t;
    if (subgraph)
    {
        switch (r.t)
        {
        case measuretype::mtbool: r.v.bv = a.a.cs->takemeas(subgraph,context,ps);
            return r;
        case measuretype::mtdiscrete: r.v.iv = a.a.ts->takemeas(subgraph,context,ps);
            return r;
        case measuretype::mtcontinuous: r.v.dv = a.a.ms->takemeas(subgraph,context,ps);
            return r;
        case measuretype::mtset: r.seti = a.a.ss->takemeas(subgraph,context,ps);
            return r;
        case measuretype::mttuple: r.seti = a.a.os->takemeas(subgraph,context,ps);
            return r;
        case measuretype::mtstring: r.v.rv = a.a.rs->takemeas(subgraph,context,ps);
            return r;
        case measuretype::mtgraph: r.v.nsv = a.a.gs->takemeas(subgraph,context,ps);
            return r;
        case measuretype::mtuncast:
                valms* vptr = new valms();
                *vptr = a.a.uc->takemeas(subgraph,context,ps);
                r.uv = vptr;
            return r;
        }

    }

    if (idx >= 0)
        switch (r.t)
        {
        case measuretype::mtbool: r.v.bv = a.a.cs->takemeas(idx,context,ps);
            return r;
        case measuretype::mtdiscrete: r.v.iv = a.a.ts->takemeas(idx,context,ps);
            return r;
        case measuretype::mtcontinuous: r.v.dv = a.a.ms->takemeas(idx,context,ps);
            return r;
        case measuretype::mtset: r.seti = a.a.ss->takemeas(idx,context,ps);
            return r;
        case measuretype::mttuple: r.seti = a.a.os->takemeas(idx,context,ps);
            return r;
        case measuretype::mtstring: r.v.rv = a.a.rs->takemeas(idx,context,ps);
            return r;
        case measuretype::mtgraph: r.v.nsv = a.a.gs->takemeas(idx,context,ps);
            return r;
        case measuretype::mtuncast: {
            auto r2 = a.a.uc->takemeas(idx,context,ps);
            while (r2.t == mtuncast)
                r2 = *r2.uv;
            return r2;
        }
    }
    switch (r.t)
    {
    case measuretype::mtbool: r.v.bv = a.a.cs->takemeas(ns,context,ps);
        return r;
    case measuretype::mtdiscrete: r.v.iv = a.a.ts->takemeas(ns,context,ps);
        return r;
    case measuretype::mtcontinuous: r.v.dv = a.a.ms->takemeas(ns,context,ps);
        return r;
    case measuretype::mtset: r.seti = a.a.ss->takemeas(ns,context,ps);
        return r;
    case measuretype::mttuple: r.seti = a.a.os->takemeas(ns,context,ps);
        return r;
    case measuretype::mtstring: r.v.rv = a.a.rs->takemeas(ns,context,ps);
        return r;
    case measuretype::mtgraph: r.v.nsv = a.a.gs->takemeas(ns,context,ps);
        return r;
    case measuretype::mtuncast: {
        auto r2 = a.a.uc->takemeas(ns,context,ps);
        while (r2.t == mtuncast)
            r2 = *r2.uv;
        return r2;
    }
    }

}

inline bool istuplezero( itrpos* tuplein )
{
    bool iszero = true;
    while (iszero && !tuplein->ended())
    {
        auto v = tuplein->getnext();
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
                delete itr;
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


class setitrformulae : public setitr
{
public:

    int size;
    evalmformula* ef;
    mrecords* rec;
    std::vector<formulaclass*> formulae;
    namedparams nps;
    int threadnumber;
    int threadcount;

    virtual LONGINT getsize() {return formulae.size();}

    virtual bool ended() {return pos+1 >= getsize();}
    virtual valms getnext()
    {
        ++pos;
        if (pos >= getsize())
        {
            valms v;
            v.t = mtdiscrete;
            v.v.iv = 0;
            return v;
        }
        if (pos >= totality.size())
        {
            totality.resize(pos+1);
            totality[pos] = ef->eval(*formulae[pos],nps,threadnumber);
        }
        return totality[pos];
    }

    setitrformulae( mrecords* recin, const int idxin, const std::vector<formulaclass*>& fcin, namedparams& npsin,
        const int threadcountin, const int threadnumberin )
        : formulae{fcin}, rec{recin}, nps{npsin}, threadcount{threadcountin}, threadnumber{threadnumberin}
    {

        ef = new evalmformula(rec,idxin);
        ef->setthreadcountforeval(threadcount);

        totality.clear();
        reset();
        // to do... search the fcin for unbound variables, and compute now if any are found
        // int n = 0;
        // bool variablefound = false;
        // while (n < fcin.size() && !variablefound)
            // variablefound = searchfcforvariable(fcin[n++]);
        // if (variablefound)
            while (!ended())
                getnext();
    }

    ~setitrformulae()
    {
        delete ef;
    }
    std::unique_ptr<setitr> clone() override {
        return std::make_unique<setitrformulae>(rec,ef->idx,formulae,nps,threadcount,threadnumber);
    }

};




class sentofcrit : public crit
{
public:
    formulaclass* fc;

    bool takemeas( neighborstype* ns, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        bool out;
        mtconverttobool(r,out);
        return out;
    }

    bool takemeas( const int idx, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        bool out;
        mtconverttobool(r,out);
        return out;
    }

    sentofcrit( mrecords* recin , const std::vector<int>& litnumpsin,
                const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
                const namedparams& npsin, const std::string& fstr, const std::string shortnamein = "" )
        : crit( recin,  shortnamein == "" ? "sn" : shortnamein, "Sentence " + fstr )
    {
        nps = npsin;
        bindnamedparams();
        fc = parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs);
    };

    ~sentofcrit() {
        delete fc;
    }

};


class formmeas : public meas
{
public:
    formulaclass* fc;


    double takemeas( neighborstype* ns, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        double out;
        mtconverttocontinuous(r,out);
        return out;
    }

    double takemeas( const int idx, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        double out;
        mtconverttocontinuous(r,out);
        return out;
    }

    formmeas( mrecords* recin , const std::vector<int>& litnumpsin, const std::vector<measuretype>& littypesin,
        const std::vector<std::string>& litnamesin,
        const namedparams& npsin, const std::string& fstr, const std::string shortnamein = "" )
        : meas( recin,  shortnamein == "" ? "fm" : shortnamein, "Formula " + fstr )
    {
        nps = npsin;
        bindnamedparams();
        fc = parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs);
    }
    ~formmeas() {
        delete fc;
    }
};


class formtally : public tally
{
public:
    formulaclass* fc;


    int takemeas( neighborstype* ns, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        LONGINT out;
        mtconverttodiscrete(r,out);
        return out;
    }

    int takemeas( const int idx, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        LONGINT out;
        mtconverttodiscrete(r,out);
        return out;
    }

    formtally( mrecords* recin , const std::vector<int>& litnumpsin,
        const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
        const namedparams& npsin, const std::string& fstr, const std::string shortnamein = "" )
            : tally( recin,  shortnamein == "" ? "ft" : shortnamein, "Int-valued formula " + fstr ) {
        nps = npsin;
        bindnamedparams();
        fc = parseformula(fstr,litnumpsin,littypesin,litnamesin,nps,&global_fnptrs);
    }

    ~formtally() {
        delete fc;
    }

};


class formset : public set
{
public:
    formulaclass* fc;
    setitr* takemeas( neighborstype* ns, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        setitr* out;
        mtconverttoset(r,out);
        claimset(r);
        return out;
    }

    setitr* takemeas( const int idx, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        setitr* out;
        mtconverttoset(r,out);
        claimset(r);
        return out;
    }

    formset( mrecords* recin , const std::vector<int>& litnumpsin,
        const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
        const namedparams& npsin, const std::string& fstr, const std::string shortnamein = "")
            : set( recin,  shortnamein == "" ? "ens" : shortnamein, "Set-valued formula " + fstr ) {
        nps = npsin;
        bindnamedparams();
        fc = parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs);
    } // known bug: -a e=V e=st(V) crashes with error unknown "st", so changed "st" lines above to "ens"

    ~formset() {
        delete fc;
    }

};


class formtuple : public set
{
public:
    formulaclass* fc;


    setitr* takemeas( neighborstype* ns, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        setitr* out;
        mtconverttotuple(r,out);
        return out;
    }

    setitr* takemeas( const int idx, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        setitr* out;
        mtconverttotuple(r,out);
        return out;
    }

    formtuple( mrecords* recin , const std::vector<int>& litnumpsin,
                const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
                const namedparams& npsin,
                const std::string& fstr, const std::string shortnamein = "" )
        : set( recin,  shortnamein == "" ? "fp" : shortnamein, "Tuple-valued formula " + fstr)
    {
        nps = npsin;
        bindnamedparams();
        fc = parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs);
    };

    ~formtuple() {
        delete fc;
    }

};


class formstring : public strmeas
{
public:
    formulaclass* fc;

    std::string* takemeas( neighborstype* ns, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        std::string* out;
        mtconverttostring(r,out);
        return out;
    }

    std::string* takemeas( const int idx, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        std::string* out;
        mtconverttostring(r,out);
        return out;
    }

    formstring( mrecords* recin , const std::vector<int>& litnumpsin,
                const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
                const namedparams& npsin,
                const std::string& fstr, const std::string shortnamein = "" )
        : strmeas( recin,  shortnamein == "" ? "fr" : shortnamein, "String-valued formula " + fstr)
    {
        nps = npsin;
        bindnamedparams();
        fc = parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs);
    };

    ~formstring() {
        delete fc;
    }

};


class formgraph : public gmeas
{
public:
    formulaclass* fc;


    neighborstype* takemeas( neighborstype* ns, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,ns);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        neighborstype* out;
        mtconverttograph(r,out);
        return out;
    }

    neighborstype* takemeas( const int idx, const params& ps ) override {
        evalmformula* ef = new evalmformula(rec,idx);
        namedparams context {};
        int i = 0;
        for (auto n : ps)
            context.push_back({nps[i++].first,n});

        const valms r = ef->eval(*fc, context);
        delete ef;
        neighborstype* out;
        mtconverttograph(r,out);
        return out;
    }

    formgraph( mrecords* recin , const std::vector<int>& litnumpsin,
                const std::vector<measuretype>& littypesin, const std::vector<std::string>& litnamesin,
                const namedparams& npsin, const std::string& fstr, const std::string shortnamein = "" )
        : gmeas( recin,  shortnamein == "" ? "fg" : shortnamein, "Graph-valued formula " + fstr )
    {
        nps = npsin;
        bindnamedparams();
        fc = parseformula(fstr,litnumpsin,littypesin,litnamesin,nps, &global_fnptrs);
    };
    ~formgraph() {
        delete fc;
    }
};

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

inline py::list translatesetitrtopython( setitr* s ) {
    py::list out {};
    auto pos = s->getitrpos(false);
    while (!pos->ended()) {
        auto v = pos->getnext();
        while (v.t == mtuncast)
            v = *v.uv;
        switch (v.t) {
            case mtset:
            case mttuple: {
                out.append ( translatesetitrtopython(v.seti));
                break;
            }
            default: {
                out.append(translatemttopython(v) );
                break;
            }
        }
    }
    delete pos;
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
        for (auto ip : ips) {
            if (ip.first == "adjmatrix") {
                py::array_t<bool> array({dim,dim});
                py::buffer_info buf = array.request();
                bool* ptr = static_cast<bool*>(buf.ptr);
                memcpy(ptr,ns->g->adjacencymatrix,dim*dim*sizeof(bool));
                kwargs["adjmatrix"] = array;
            } else if (ip.first == "dim") {
                kwargs["dim"] = dim;
            } else if (ip.first == "Edges") {
                auto edges = graphedges(ns->g);
                int sz = edges.size();
                py::array_t<vertextype> array({sz,2});
                py::buffer_info buf = array.request();
                vertextype* ptr = static_cast<vertextype*>(buf.ptr);
                int j = 0;
                for (auto e : edges) {
                    ptr[2*j] = e.first;
                    ptr[2*j++ + 1] = e.second;
                }
                kwargs["Edges"] = array;
            } else if (ip.first == "Nonedges") {
                auto nonedges = graphnonedges(ns->g);
                int sz = nonedges.size();
                py::array_t<vertextype> array({sz,2});
                py::buffer_info buf = array.request();
                vertextype* ptr = static_cast<vertextype*>(buf.ptr);
                int j = 0;
                for (auto e : nonedges) {
                    ptr[2*j] = e.first;
                    ptr[2*j++ + 1] = e.second;
                }
                kwargs["Nonedges"] = array;
            } else if (ip.first == "Neighborslist") {
                py::array_t<vertextype> array( {dim,dim});
                py::buffer_info buf = array.request();
                vertextype* ptr = static_cast<vertextype*>(buf.ptr);
                memcpy(ptr,ns->neighborslist,dim*dim*sizeof(vertextype));
                kwargs["Neighborslist"] = array;
            } else if (ip.first == "Nonneighborslist") {
                py::array_t<int> array({dim,dim});
                py::buffer_info buf = array.request();
                vertextype* ptr = static_cast<vertextype*>(buf.ptr);
                memcpy(ptr,ns->nonneighborslist,dim*dim);
                kwargs["Nonneighborslist"] = array;
            } else if (ip.first == "degrees") {
                py::array_t<int> array(dim);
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
            while (a.t == mtuncast)
                a = *a.uv;
            if (a.t == mtset || a.t == mttuple)
                kwargs[s] = translatesetitrtopython(a.seti);
            else
                kwargs[s] = translatemttopython(a);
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
inline setitr* pyarraytosetitr(py::array r) {
    std::vector<valms> res {};
    for (auto a : r) {
        valms v;
        v = pyrestovalms(a);
        res.push_back(v);
    }
    return new setitrmodeone(res);

}
inline valms pyrestovalms(py::handle a) {
    valms v;
    py::type obj_type = py::type::of(a);
    // std::cout << "returned set component type: " << static_cast<std::string>(py::str(obj_type.attr("__name__")));
    auto types = static_cast<std::string>(py::str(obj_type.attr("__name__")));
    if (types == "int64" || types == "int32" || types == "int") {
        v.t = mtdiscrete;
        v.v.iv = a.cast<int>();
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
    valms takemeas( const int idx, const params& ps ) override {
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

class setitrpaths : public setitrmodeone
{
public:
    vertextype v1,v2;
    graphtype* g;
    neighborstype* ns;

    void compute() override
    {
        if (computed)
            return;
        // for (auto p : totality)
            // delete p.seti;
        totality.clear();
        std::vector<std::vector<vertextype>> out {};
        pathsbetweentuples(g,ns,v1,v2,out);

        totality.resize(out.size());
        int j = 0;
        for (auto path : out)
        {
            totality[j].t = mttuple;
            totality[j++].seti = new setitrtuple<int>(path);
        }
        computed = true;
        pos = -1;
    }

    setitrpaths( graphtype* gin, neighborstype* nsin, vertextype v1in, vertextype v2in )
        : g{gin}, ns{nsin}, v1{v1in}, v2{v2in}
    {
        generative = true;
        compute();
    }

    ~setitrpaths()
    {
        // for (auto p : totality)
            // delete p.seti;
    }

};


class setitrcyclesv : public setitrmodeone
{
public:
    vertextype v;
    graphtype* g;
    neighborstype* ns;

    void compute() override
    {
        if (computed)
            return;
        // for (auto p : totality)
            // delete p.seti;
        totality.clear();
        std::vector<std::vector<vertextype>> out {};
        cyclesvset(g,ns,v,out);

        // for (int i = 0; i < out.size(); ++i)
        // {
        // std::cout << "{";
        // for (int j = 0; j < out[i].size(); ++j)
        // std::cout << out[i][j] << ", ";
        // std::cout << "}" << std::endl;
        // }

        totality.resize(out.size());
        int j = 0;
        for (auto cycle : out)
        {
/*            std::vector<valms> pathvalms;

            pathvalms.resize(cycle.size());
            for (int i = 0; i < cycle.size(); ++i)
            {
                pathvalms[i].t = mtdiscrete;
                pathvalms[i].v.iv = cycle[i];
            }*/
            totality[j].t = mttuple;
            totality[j++].seti = new setitrtuple<int>(cycle);
        }
        computed = true;
        pos = -1;
    }

    setitrcyclesv( graphtype* gin, neighborstype* nsin, vertextype vin )
        : g{gin}, ns{nsin}, v{vin} {
        generative = true;
        compute();
    }

    ~setitrcyclesv()
    {
        // for (auto p : totality)
            // delete p.seti;
    }

};

class setitrcycles : public setitrmodeone
{
public:
    graphtype* g;
    neighborstype* ns;

    void compute() override
    {
        if (computed)
            return;
        // for (auto p : totality)
            // delete p.seti;
        totality.clear();
        std::vector<std::vector<vertextype>> out {};
        cyclesset(g,ns,out);

        // for (int i = 0; i < out.size(); ++i)
        // {
        // std::cout << "{";
        // for (int j = 0; j < out[i].size(); ++j)
        // std::cout << out[i][j] << ", ";
        // std::cout << "}" << std::endl;
        // }

        totality.resize(out.size());
        int j = 0;
        for (auto cycle : out)
        {
            /* std::vector<valms> pathvalms;
            pathvalms.resize(cycle.size());
            for (int i = 0; i < cycle.size(); ++i)
            {
                pathvalms[i].t = mtdiscrete;
                pathvalms[i].v.iv = cycle[i];
            } */
            totality[j].t = mttuple;
            totality[j++].seti = new setitrtuple<int>(cycle);
        }
        computed = true;
        pos = -1;
    }

    setitrcycles( graphtype* gin, neighborstype* nsin )
        : g{gin}, ns{nsin}
    {
        generative = true;
        compute();
    }

    ~setitrcycles()
    {
        // for (auto p : totality)
            // delete p.seti;
    }

};

class abstractmakesubset {
public:
    virtual setitr* makesubset( const int maxint, bool* elts ) {return nullptr;};
    virtual int lookupidx( const int idxin ) {return idxin;}
    virtual int getmaxint() {std::cout << "using abstract virtual method: error\n"; return 0;}
};
class abstractmakesubsegment
{
public:
    virtual setitr* makesubsegment(const int start, const int end ) {
        std::cout << "using abstract virtual method: error\n"; return nullptr;};
    virtual int getlength() {std::cout << "using abstract virtual method: error\n"; return 0;}
};

/*
class abstractmakeinitialsegment : public abstractmakesubsegment {
public:
    setitr* makesubsegment(const int length ) override
    {
        return this->makesubsegment(0,length);
    }
    virtual int getlength() {std::cout << "using abstract virtual method: error\n"; return 0;}
};
*/
class abstractmakereverse
{
public:
    virtual setitr* makereverse() {
        std::cout << "using abstract virtual method: error\n"; return nullptr;};
    virtual int getlength() {std::cout << "using abstract virtual method: error\n"; return 0;}
};


class fastmakesubset : public abstractmakesubset {
public:
    setitrint* superset;
    setitr* makesubset( const int maxint, bool* elts ) {
        auto out = new setitrint( maxint, elts);
        // auto itrint = new setitrint( maxint, elts);
        // auto out = new setitrsubset( superset->getitrpos(true), itrint );
        return out;
    }
    int lookupidx( const int idxin )  override {
        return superset->totality[idxin].v.iv;
    }
    int getmaxint() override {
        // return superset->getsize() - 1;
        return superset->maxint;
    }
    fastmakesubset( setitrint* supersetin ) : superset{supersetin} {
        superset->compute();
    }
};
class fastmake2dsubset : public abstractmakesubset {
public:
    setitrint2d* superset;
    setitr* makesubset( const int maxint, bool* elts ) {
        // auto itrint = new setitrint( maxint, elts);
        // auto out = new setitrint2dsymmetric( superset->dim1, itrint );

        auto out = new setitrint2dsymmetric( superset->dim1, elts );

        return out;
    }
    int lookupidx( const int idxin )  override {
        return superset->itrint->totality[idxin].v.iv;
    }
    int getmaxint() override {
        // return superset->getsize() - 1;
        return superset->itrint->maxint;
    }
    fastmake2dsubset( setitrint2d* supersetin ) : superset{supersetin} {
        if (!superset->itrint->computed)
            superset->itrint->compute();
    }
};
class fastmakesssubset : public abstractmakesubset {
public:
    setitrsubset* superset;
    setitr* makesubset( const int maxint, bool* elts ) {
        auto itrint = new setitrint( maxint, elts);
        auto out = new setitrsubset( superset->superset->parent->getitrpos(), itrint );
        // return itrint;
        return out;
    }
    int lookupidx( const int idxin )  override {
        return superset->itrint->totality[idxin].v.iv;
    }
    int getmaxint() override {
        // return superset->getsize() - 1;
        return superset->itrint->maxint;
    }
    fastmakesssubset( setitrsubset* supersetin ) : superset{supersetin} {
        superset->itrint->compute();
    }
};
class slowmakesubset : public abstractmakesubset {
public:
    setitr* superset;
    setitr* makesubset( const int maxint, bool* elts ) {
        auto itrint = new setitrint( maxint, elts );
        auto out = new setitrsubset( superset->getitrpos(true), itrint );
        return out;
    }
    int getmaxint() override {
        return superset->getsize() - 1;
    }
    slowmakesubset( setitr* supersetin ) : superset{supersetin} {}
};

template<typename T>
class fastmakesubsegment : public abstractmakesubsegment {
public:
    setitrtuple<T>* supertuple;
    setitr* makesubsegment( const int start, const int stop ) override {
        int length = stop - start;
        if (length <= 0)
            return new setitrtuple<T>(0);
        T* newelts = new T[length];
//        if (length > supertuple->length)
//            std::cout << "Length error in tuple initial segment\n";
        memcpy(newelts,&supertuple->elts[start],sizeof(T)*length);
        auto out = new setitrtuple<T>( length, newelts);
        return out;
    }
    int getlength() override
    {
        return supertuple->length;
    }
    fastmakesubsegment( setitrtuple<T>* supertuplein ) : supertuple{supertuplein} {
        supertuple->compute();
    }
};
class setitrsubsegment : public setitr
{
public:
    itrpos* superset {};
    int start, stop;
    // int cutoff;
    void setsuperset( itrpos* supersetposin )
    {
        superset = supersetposin;
        reset();
    }
    LONGINT getsize() override
    {
        return stop - start;
        // return cutoff >= 0 ? cutoff : 0;
    }
    valms getnext() override
    {
        valms res;
        if (++pos < totality.size())
            return totality[pos];
        if (pos >= stop-start) {
            std::cout << "indexing beyond subsegment\n";
            res.t = mtbool;
            res.v.bv = false;
            return res;
        }
        res = superset->getnext();
        totality.resize(pos + 1);
        if (pos >= 0)
            totality[pos] = res;
        return res;
    }
    void reset() override
    {
        superset->reset();
        pos = -1;
        for (int i = 0; i < start; ++i)
            superset->getnext();
    }
    bool ended() override
    {
        return pos + 1 >= stop - start;
        // return pos + 1 >= cutoff;
    }
    setitrsubsegment(itrpos* supersetin, const int startin, const int stopin) : superset{supersetin},
    start{startin}, stop{stopin}
    {
        if (stop < start)
            std::cout << "setitrsubsegment called with stop < start\n";
        superset->parent->usecount++;
        t = superset->parent->t;
        pos = -1;
        totality.resize(0);
        reset();
    };
    setitrsubsegment() : superset{}
    {
        t = mtdiscrete;
        pos = -1;
    };
    ~setitrsubsegment() override {
        superset->parent->usecount--;
        delete superset;
    }
    std::unique_ptr<setitr> clone() override {
        return std::make_unique<setitrsubsegment>(superset,start,stop);
    }

};
class setitrreverse : public setitr
{
public:
    itrpos* superset {};
    void setsuperset( itrpos* supersetposin )
    {
        superset = supersetposin;
        reset();
    }
    LONGINT getsize() override
    {
        return superset->getsize();
    }
    valms getnext() override
    {
        valms res;
        if (++pos < totality.size())
            return totality[pos];
        if (pos >= getsize()) {
            std::cout << "indexing beyond reversed tuple\n";
            res.t = mtbool;
            res.v.bv = false;
            return res;
        }
        std::cout << "Error reversing tuple\n";
        res.t = mtbool;
        res.v.bv = false;
        return res;
        return res;
    }
    void reset() override
    {
        superset->reset();
        pos = -1;
        int sz = getsize();
        totality.resize(sz);
        for (int i = 0; i < sz; ++i)
            totality[sz-i-1] = superset->getnext();
    }
    bool ended() override
    {
        return pos + 1 >= getsize();
    }
    setitrreverse(itrpos* supersetin) : superset{supersetin}
    {
        superset->parent->usecount++;
        t = superset->parent->t;
        pos = -1;
        totality.resize(0);
        reset();
    };
    setitrreverse() : superset{}
    {
        t = mtdiscrete;
        pos = -1;
    };
    ~setitrreverse() override {
        superset->parent->usecount--;
        delete superset;
    }
};

class slowmakesubsegment : public abstractmakesubsegment {
public:
    setitr* supertuple;
    setitr* makesubsegment(const int start, const int stop ) {
        auto out = new setitrsubsegment( supertuple->getitrpos(), start, stop );
        return out;
    }
    int getlength() override
    {
        return supertuple->getsize();
    }
    slowmakesubsegment( setitr* supertuplein ) : supertuple{supertuplein} {}
};
class slowmakereverse : public abstractmakereverse {
public:
    setitr* supertuple;
    setitr* makereverse() {
        auto out = new setitrreverse( supertuple->getitrpos() );
        return out;
    }
    int getlength() override
    {
        return supertuple->getsize();
    }
    slowmakereverse( setitr* supertuplein ) : supertuple{supertuplein} {}
};

inline abstractmakesubset* getsubsetmaker( setitr* superset ) {
    if (setitrint* cast = dynamic_cast<setitrint*>(superset))
        return new fastmakesubset( cast );
     if (setitrint2dsymmetric* cast2d = dynamic_cast<setitrint2dsymmetric*>(superset))
        return new fastmake2dsubset( cast2d );
    // if (setitrsubset* castss = dynamic_cast<setitrsubset*>(superset))
        // return new fastmakesssubset( castss );
    return new slowmakesubset( superset );
}

inline abstractmakesubsegment* getsubsegmentmaker( setitr* superset ) {
    if (setitrtuple<int>* cast = dynamic_cast<setitrtuple<int>*>(superset))
        return new fastmakesubsegment<int>( cast );
    if (setitrtuple<bool>* cast = dynamic_cast<setitrtuple<bool>*>(superset))
        return new fastmakesubsegment<bool>( cast );
    if (setitrtuple<double>* cast = dynamic_cast<setitrtuple<double>*>(superset))
        return new fastmakesubsegment<double>( cast );
    return new slowmakesubsegment( superset );
}

inline abstractmakereverse* getreversemaker( setitr* superset ) {
    /*
    if (setitrtuple<int>* cast = dynamic_cast<setitrtuple<int>*>(superset))
        return new fastmakesubsegment<int>( cast );
    if (setitrtuple<bool>* cast = dynamic_cast<setitrtuple<bool>*>(superset))
        return new fastmakesubsegment<bool>( cast );
    if (setitrtuple<double>* cast = dynamic_cast<setitrtuple<double>*>(superset))
        return new fastmakesubsegment<double>( cast );*/
    return new slowmakereverse( superset );
}


class setitrpowerset : public setitr
{
protected:
    int subsetsize;
    int supersetsize;
    int maxint;
    std::vector<int> subsetsv;
    int possubsetsv;
    int numberofsubsets = 1;
    setitrset inprocesssupersetitr;
    std::vector<valms> subsets {};
    // setitrsubset subsetitr;
    itrpos* supersetpos {};
    itrpos* inprocesssupersetpos;

    abstractmakesubset* subsetmaker;

    std::vector<std::vector<int>> ssvs {};
    int posssv;

public:

    setitr* supersetitr;

    void reset() override
    {
        // supersetsize = supersetitr->getsize();
        subsetsize = 0;
        // possubsetsv = -1;
        numberofsubsets = 1;
        // subsetsv.clear();
        // subsets.clear();
        // if (!supersetpos)
            // supersetpos = supersetitr->getitrpos();
        // supersetpos->reset();
        // inprocesssupersetpos->reset();
        pos = -1;
        posssv = -1;
    }
    bool ended() override
    {
        return posssv+1 >= numberofsubsets && subsetsize >= supersetsize;
        // return (subsetsize >= supersetsize-1) && (possubsetsv >= numberofsubsets-1);
    }
    valms getnext() override  // override this and then invoke it alongside populating elts
    {
        if (pos+1 < totality.size())
            return totality[++pos];

        valms r;
        r.t = mtset;

        bool* elts = new bool[maxint+1];
        // auto subset = new setitrsubset(supersetpos);
        // r.seti = subset;
        if (++posssv >= numberofsubsets)
        {
            ++subsetsize;
            if (ssvs.size() <= subsetsize) {
                ssvs.resize(ssvs.size()+1);
                enumsizedsubsets(0,subsetsize,nullptr,0,supersetsize,&(ssvs[subsetsize]));
                numberofsubsets = ssvs[subsetsize].size()/subsetsize;
            }
            posssv = 0;
        }
        // if (posssv == 0)
            // std::cout << "posssv == 0, subsetsize == " << subsetsize << " numberofsubsets == " << numberofsubsets << "\n";
        //memset(subset->itrint->elts, false, supersetsize*sizeof(bool));
        memset(elts,false,(maxint+1)*sizeof(bool));
        for (int j = 0; j < subsetsize; ++j)
            // subset->itrint->elts[ssvs[subsetsize][posssv*subsetsize + j]] = true;
            // elts[ssvs[subsetsize][posssv*subsetsize + j]] = true;
            elts[subsetmaker->lookupidx(ssvs[subsetsize][posssv*subsetsize + j])] = true;
        // if (subset.size() > 0)
        // subset->elts[subset->maxint] = true;
        // subset->itrint->computed = false;
        // subset->reset();
        r.seti = subsetmaker->makesubset(maxint,elts);
        totality.resize(++pos+1);
        totality[pos] = r;

        return r;

    }

    LONGINT getsize() override
    {
        if (supersetpos)
            return pow(2,supersetsize);
        return 0;
    }

    setitrpowerset(setitr* setin)
        : supersetitr{setin}, inprocesssupersetitr(), subsetmaker{getsubsetmaker(setin)}
    {
        generative = true;
        supersetitr->usecount++;
        t = mtset;
        if (supersetitr) {
            supersetsize = supersetitr->getsize();
            maxint = subsetmaker->getmaxint();
        } else {
            supersetsize = 0;
            maxint = -1;
        }
        // inprocesssupersetitr.totality.resize(0);
        // inprocesssupersetpos = inprocesssupersetitr.getitrpos();
        // subsetitr.setsuperset(inprocesssupersetpos);
        supersetpos = supersetitr->getitrpos(false);

        // ssvs.resize(supersetsize+1);
        // for (int i = 0; i <= supersetsize; ++i)
        //    enumsizedsubsets(0,i,nullptr,0,supersetsize,&(ssvs[i]));

        ssvs.resize(1);
        enumsizedsubsets(0,0,nullptr,0,supersetsize,&(ssvs[0]));
        reset();
        // subsetsize = 0;
        // numberofsubsets = 1;
        // posssv = -1;
    }
    setitrpowerset() : supersetitr{nullptr}, inprocesssupersetitr()
    {
        generative = true;
        t = mtset;
        supersetsize = 0;
        maxint = -1;
        supersetpos = nullptr;
        // inprocesssupersetpos = inprocesssupersetitr.getitrpos();
        // subsetitr.setsuperset(inprocesssupersetpos);
    }
    ~setitrpowerset() override
    {
        if (supersetitr)
            supersetitr->usecount--;
        delete supersetpos;
        delete subsetmaker;
    }
};

class setitrchoicefunctions : public setitr
{
protected:
    int numberoftuples;
    long LONGINT sz;
    long LONGINT howmanycomputed = 0;
    setitr* currentset;
    std::vector<valms> currentchoice {};
    std::vector<int> respectivesizes {};
public:
    setitr* supersetitr;

    void reset() override
    {
        pos = -1;
    }
    LONGINT getsize() override
    {
        return sz;
    }
    bool ended()
    {
        return pos+1 >= sz;
    }
    valms getnext() override
    {
        if (++pos < howmanycomputed)
            return totality[pos];

        valms res;

        if (pos >= sz)
        {
            std::cout << "Indexing beyond size in setitrchoicefunction\n";
            valms w;
            w.t = mtbool;
            w.v.bv = false;
            res = w;
            return res;
        }

        currentset = new setitrmodeone(currentchoice);
        res.seti = currentset;
        res.t = mttuple;
        totality.resize(pos+1);
        totality[pos] = res;
        int index = 0;

        if (++(currentchoice[index].v.iv) >= respectivesizes[index])
        {
            currentchoice[index].v.iv = 0;
            while (++index < numberoftuples && ++(currentchoice[index].v.iv) >= respectivesizes[index])
            {
               currentchoice[index].v.iv = 0;
            }
        }
        howmanycomputed = pos+1;
        return res;
    }

    setitrchoicefunctions(setitr* setin) : supersetitr{setin}
    {
        t = mttuple;
        numberoftuples = supersetitr->getsize();
        currentchoice.resize(numberoftuples);
        respectivesizes.resize(numberoftuples);
        itrpos* itr = supersetitr->getitrpos(false);
        int i = 0;
        sz = itr->ended() ? 0 : 1;
        while (!itr->ended() && sz > 0)
        {
            auto v = itr->getnext();
            respectivesizes[i] = v.seti->getsize();
            sz *= respectivesizes[i];
            currentchoice[i].t = mtdiscrete;
            currentchoice[i++].v.iv = 0;
        }
        delete itr;
        reset();
        // totality.resize(sz);
        // while (!ended())
            // getnext();
    }
    ~setitrchoicefunctions() {}

};


class setitrchoicefunctions2 : public setitr
{
protected:
    int numberoftuples;
    long LONGINT sz;
    long LONGINT howmanycomputed = 0;
    setitr* currentset;
    std::vector<valms> currentchoice {};
    std::vector<int> respectivesizes {};
public:
    setitr* supersetitr;

    void reset() override
    {
        pos = -1;
    }
    LONGINT getsize() override
    {
        return sz;
    }
    bool ended()
    {
        return pos+1 >= sz;
    }
    valms getnext() override
    {
        if (++pos < howmanycomputed)
            return totality[pos];

        valms res;

        if (pos >= sz)
        {
            std::cout << "Indexing beyond size in setitrchoicefunction\n";
            valms w;
            w.t = mtbool;
            w.v.bv = false;
            res = w;
            return res;
        }

        currentset = new setitrmodeone(currentchoice);
        res.seti = currentset;
        res.t = mttuple;
        totality.resize(pos+1);
        totality[pos] = res;
        int index = 0;

        if (++(currentchoice[index].v.iv) >= respectivesizes[index])
        {
            currentchoice[index].v.iv = respectivesizes[index] > 0 ? 0 : -1;
            while (++index < numberoftuples && ++(currentchoice[index].v.iv) >= respectivesizes[index])
            {
               currentchoice[index].v.iv = respectivesizes[index] > 0 ? 0 : -1;
            }
        }
        howmanycomputed = pos+1;
        return res;
    }

    setitrchoicefunctions2(setitr* setin) : supersetitr{setin}
    {
        t = mttuple;
        numberoftuples = supersetitr->getsize();
        currentchoice.resize(numberoftuples);
        respectivesizes.resize(numberoftuples);
        itrpos* itr = supersetitr->getitrpos(false);
        int i = 0;
        sz = 1;
        while (!itr->ended())
        {
            auto v = itr->getnext();
            respectivesizes[i] = v.seti->getsize();
            sz *= respectivesizes[i] > 0 ? respectivesizes[i] : 1;
            currentchoice[i].t = mtdiscrete;
            if (respectivesizes[i] <= 0)
                currentchoice[i++].v.iv = -1;
            else
                currentchoice[i++].v.iv = 0;
        }
        delete itr;
        reset();
        // totality.resize(sz);
        // while (!ended())
            // getnext();
    }
    ~setitrchoicefunctions2() {}

};

class setitrmaps : public setitr
{
protected:
    unsigned int tosize;
    unsigned int fromsize;
    long LONGINT sz;
    long LONGINT howmanycomputed = 0;
    setitr* currentset;
    std::vector<valms> currentchoice {};
public:
    setitr* supersetitr;

    void reset() override
    {
        pos = -1;
    }
    LONGINT getsize() override
    {
        return sz;
    }
    bool ended()
    {
        return pos+1 >= sz;
    }
    valms getnext() override
    {
        if (++pos < howmanycomputed)
            return totality[pos];

        valms res;

        if (pos >= sz)
        {
            std::cout << "Indexing beyond size in setitrmaps\n";
            valms w;
            w.t = mtbool;
            w.v.bv = false;
            res = w;
            return res;
        }

        currentset = new setitrmodeone(currentchoice);
        res.seti = currentset;
        res.t = mttuple;
        totality.resize(pos+1);
        totality[pos] = res;
        int index = 0;

        if (++(currentchoice[index].v.iv) >= tosize)
        {
            currentchoice[index].v.iv = 0;
            while (++index < fromsize && ++(currentchoice[index].v.iv) >= tosize)
            {
               currentchoice[index].v.iv = 0;
            }
        }
        howmanycomputed = pos+1;
        return res;
    }

    setitrmaps(int fromsizein, int tosizein) : fromsize(fromsizein), tosize(tosizein)
    {
        t = mttuple;
        currentchoice.resize(fromsize);
        int i = 0;
        sz = pow(tosize,fromsize);
        for (int i = 0; i < fromsize; ++i)
        {
            currentchoice[i].t = mtdiscrete;
            currentchoice[i].v.iv = 0;
        }
        reset();
    }
    ~setitrmaps() {}

};


class setitrsizedsubset : public setitr
{
public:
    itrpos* setA;
    int supersetsize;
    int maxint;

    std::vector<int> posAprimes {};
    int size = 2;

    abstractmakesubset* subsetmaker;

    LONGINT getsize() override
    {
        // if (setA->parent == this)
        // {
            // std::cout << "Circular reference in setitrsizedsubset::getsize()\n";
            // return 0;
        // }
        int s = setA->getsize();
        //double res1 = tgamma(s+1);
        //double res2 = tgamma(s+1-size)*tgamma(size+1); // commented out due to floating point error and simply too large
        return nchoosek(s,size);
    }

    void reset() override
    {
        pos = -1;
        setA->reset();
        if (size > 0)
        {
            posAprimes.resize(size-1);
            for (int i = 0; i+1 < size; ++i)
                posAprimes[i] = i;
        } else
        {
            posAprimes.resize(0);
        }
    }
    bool ended() override
    {
        bool res;
        if (size == 0)
            res = pos+1 >= 1;
        else
        {
            res = setA->ended();
            int s = setA->getsize();
            for (int i = 0; i+1 < size; ++i)
                res = res && (posAprimes[i] == s - size + i);
        }
        return res;
    }
    valms getnext() override
    {
        if (++pos < totality.size())
            return totality[pos];
        valms r;
        r.t = mtset;
        // auto subset = new setitrsubset(setA);
        // r.seti = subset;
        bool inced = false;
        while (!setA->ended() && setA->pos+1 < size)
        {
            inced = true;
            setA->getnext();
        }
        for (int i = 0; !inced && i+1 < size; ++i)
        {
            if (i+2 == size)
            {
                if (posAprimes[i] + 1 == setA->pos)
                    continue;
            } else
                if (posAprimes[i] + 1 == posAprimes[i+1])
                    continue;
            ++posAprimes[i];
            for (int j = 0; j < i; ++j)
                posAprimes[j] = j;
            inced = true;
        }

        if (!inced)
        {
            setA->getnext();
            for (int i = 0; i < size-1; ++i)
            {
                posAprimes[i] = i;
            }
        }
        auto elts = new bool[maxint+1];
        memset(elts, false, (maxint+1)*sizeof(bool));
        if (size > 0)
            // elts[setA->pos] = true;
            elts[subsetmaker->lookupidx(setA->pos)] = true;
        for (int i = 0; i + 1 < size; ++i)
            // elts[posAprimes[i]] = true;
            elts[subsetmaker->lookupidx(posAprimes[i])] = true;
//        memset(subset->itrint->elts, false, (subset->itrint->maxint+1)*sizeof(bool));
//        if (size > 0)
//            subset->itrint->elts[setA->pos] = true;
//        for (int i = 0; i < size-1; ++i)
//            subset->itrint->elts[posAprimes[i]] = true;
        // r.setsize = size;
        r.seti = subsetmaker->makesubset(maxint, elts);

        // if (maxint+1 > setA->getsize())
            // std::cout << "ALERT maxint discrepancy, setA->getsize() == " << setA->getsize() << "\n";
        totality.resize(pos+1);
        totality[pos] = r;
        // std::cout << "pos " << pos << ": ";
        // for (int i = 0; i < size-1; ++i)
            // std::cout << posAprimes[i] << ", ";
        // std::cout << setA->pos << std::endl;
        return r;
    }
    setitrsizedsubset(setitr* Ain, int sizein ) : setA{Ain ? Ain->getitrpos(false) : nullptr}, size{sizein},
        supersetsize{Ain ? Ain->getsize() : 0}, subsetmaker{getsubsetmaker(Ain)}
    {
        generative = true;
        if (Ain)
            maxint = subsetmaker->getmaxint();
        // if (maxint+1 > setA->getsize())
            // std::cout << "ALERT2 maxint discrepancy, setA->getsize() == " << setA->getsize() << "\n";
        t = mtset;
        if (Ain == this)
            std::cout << "Circular reference in setitrsizedsubset(); expect segfault\n";
        if (setA)
            reset();

    }
    ~setitrsizedsubset() override
    {
        delete setA;
        delete subsetmaker;
    //   for (auto t : totality) // this is handled by ~setitr() above
    //       delete t.seti;
    //   setitr::~setitr();
    }
};




class setitrsetpartitions : public setitr
{
public:
    itrpos* setA;
    int supersetsize;

    bool endedvar;
    std::vector<int> sequence {};
    std::vector<setitr*> subsets {};

    abstractmakesubset* subsetmaker;

    int maxint;

    void codesubsets() {
        subsets.resize(supersetsize);

        int max = 0;
        for (int i = 0; i < supersetsize; ++i)
        {
            // subsets[i] = new setitrsubset(setA);
            auto elts = new bool[maxint+1];
            memset(elts, false, (maxint+1)*sizeof(bool));
            for (int j = 0; j < supersetsize; ++j)
            {
                // elts[j] = sequence[j] == i;
                elts[subsetmaker->lookupidx(j)] = sequence[j] == i;
                // subsets[i]->itrint->elts[j] = sequence[j] == i;
                max = max < sequence[j] ? sequence[j] : max;
            }
            subsets[i] = subsetmaker->makesubset(maxint, elts);
            subsets[i]->reset();
        }
        subsets.resize(max+1);

    }

    LONGINT getsize() override
    {
        supersetsize = setA->getsize();
        maxint = subsetmaker->getmaxint();
        return bellNumber(supersetsize);
    }

    void reset() override
    {
        pos = -1;
        supersetsize = setA->getsize();
        setA->reset();
        sequence.resize(supersetsize);
        for (int i = 0; i < supersetsize; ++i)
            sequence[i] = 0;
        endedvar = supersetsize == 0;
        // for (auto t : totality)
            // delete t.seti;
        totality.clear();
        // for (auto s : subsets)
            // delete s;
        subsets.clear();
    }
    bool ended() override
    {
        return endedvar;
    }
    valms getnext() override
    {
        if (pos+1 < totality.size())
            return totality[++pos];
        ++pos;
        if (!endedvar)
        {
            codesubsets();
            std::vector<valms> tot {};
            for (auto s : subsets)
            {
                valms v;
                v.t = mtset;
                v.seti = s;
                tot.push_back(v);
            }
            totality.resize(pos+1);
            valms u;
            u.t = mtset;
            u.seti = new setitrmodeone(tot);
            totality[pos] = u;

            int j = supersetsize;
            bool incrementable = false;
            endedvar = false;
            while (j > 1 && !incrementable)
            {
                --j;
                int i = j-1;
                while (!incrementable && i >= 0)
                    incrementable = sequence[j] <= sequence[i--];
            }
            if (incrementable)
            {
                sequence[j]++;
                for (int k = j+1; k < supersetsize; ++k)
                    sequence[k] = 0;

            } else
                endedvar = true;
            return totality[pos];
        }
        std::cerr << "setitrsetpartitions: ended\n";
        valms v;
        v.t = mtset;
        v.seti = new setitrint(-1);
        return v;
    }

    setitrsetpartitions(setitr* Ain ) : setA{Ain ? Ain->getitrpos(false) : nullptr},
    subsetmaker{Ain ? getsubsetmaker(Ain) : nullptr}
    {
        generative = true;
        setA->parent->usecount++;
        if (Ain == this)
            std::cerr << "Circular reference in setitrsetpartitions(); expect segfault\n";
        if (setA)
            reset();
        maxint = subsetmaker->getmaxint();
    }


    ~setitrsetpartitions()
    {
        setA->parent->usecount--;
        delete setA;
        // for (auto s : subsets)
        // {
            // delete s;
        // }
        // subsets.clear();
        delete subsetmaker;
        // for (auto t : totality) // this is handled by ~setitr() above
            // delete t.seti;
    }
};


/** From Google Gemini
 * Recursive backtracking function to partition the set.
 * @param elements The initial full set of elements.
 * @param index The current element index being processed.
 * @param targetPartitions The exact number of subsets required (n).
 * @param currentPartitions The active structure holding the subsets.
 */
inline void getnPartitions(const size_t setsize,
                   size_t index,
                   size_t targetPartitions,
                   std::vector<std::vector<size_t>>& currentPartitions,
                   std::vector<std::vector<std::vector<size_t>>>& nPartitions) {

    size_t remainingElements = setsize - index;
    size_t currentSize = currentPartitions.size();

    // Pruning 1: If remaining elements aren't enough to reach target partitions
    if (currentSize + remainingElements < targetPartitions) return;

    // Pruning 2: If we have already exceeded the target number of partitions
    if (currentSize > targetPartitions) return;

    // Base Case: All elements are assigned
    if (index == setsize) {
        if (currentSize == targetPartitions) {
            nPartitions.push_back(currentPartitions);
        }
        return;
    }

    // Choice 1: Add the element to each of the existing subsets
    for (size_t i = 0; i < currentSize; ++i) {
        currentPartitions[i].push_back(index);
        getnPartitions(setsize, index + 1, targetPartitions, currentPartitions, nPartitions);
        currentPartitions[i].pop_back(); // Backtrack
    }

    // Choice 2: Add the element to a brand new subset
    if (currentSize < targetPartitions)
    {
        std::vector<size_t> singleton {index};
        currentPartitions.push_back(singleton);
        getnPartitions(setsize, index + 1, targetPartitions, currentPartitions, nPartitions);
        currentPartitions.pop_back(); // Backtrack
    }
}

class setitrsetnpartitions : public setitr
{
protected:
    itrpos* setA;
    abstractmakesubset* subsetmaker;
    int maxint;
    int supersetsize;
    int numberofpartitions;
    bool computed = false;
    bool endedvar = false;
    std::vector<setitr*> subsets {};
    std::vector<int> sequence {};
public:

    LONGINT getsize() override
    {
        supersetsize = setA->getsize();
        maxint = subsetmaker->getmaxint();
        return stirling(supersetsize,numberofpartitions);
    }

    void reset() override
    {
        pos = -1;
        supersetsize = setA->getsize();
        setA->reset();
        computed = false;
        totality.clear();
        endedvar = supersetsize == 0 || numberofpartitions == 0;
        sequence.resize(supersetsize);
        for (int i = 0; i < supersetsize; ++i)
            sequence[i] = 0;
        subsets.clear();
    }
    bool ended() override
    {
        return endedvar;
    }
    void codesubsets() {
        subsets.resize(supersetsize);

        int max = 0;
        for (int i = 0; i < supersetsize; ++i)
        {
            // subsets[i] = new setitrsubset(setA);
            auto elts = new bool[maxint+1];
            memset(elts, false, (maxint+1)*sizeof(bool));
            for (int j = 0; j < supersetsize; ++j)
            {
                // elts[j] = sequence[j] == i;
                elts[subsetmaker->lookupidx(j)] = sequence[j] == i;
                // subsets[i]->itrint->elts[j] = sequence[j] == i;
                max = max < sequence[j] ? sequence[j] : max;
            }
            subsets[i] = subsetmaker->makesubset(maxint, elts);
            subsets[i]->reset();
        }
        subsets.resize(max+1);
    }

    valms getnext() override
    {
        if (!computed && !endedvar)
        {
            std::vector<std::vector<size_t>> currentPartitions {};
            std::vector<std::vector<std::vector<size_t>>> nPartitions {};
            getnPartitions(supersetsize, 0,numberofpartitions,currentPartitions,nPartitions);
            subsets.resize(nPartitions.size());
            totality.resize(nPartitions.size());
            for (int p = 0; p < nPartitions.size(); ++p)
            {
                for (int i = 0; i < nPartitions[p].size(); ++i)
                {
                    for (int j = 0; j < nPartitions[p][i].size(); ++j)
                    {
                        sequence[nPartitions[p][i][j]] = i;
                    }

                }
                codesubsets();

                std::vector<valms> tot {};
                for (auto s : subsets)
                {
                    valms v;
                    v.t = mtset;
                    v.seti = s;
                    tot.push_back(v);
                }
                valms u;
                u.t = mtset;
                u.seti = new setitrmodeone(tot);
                totality[p] = u;
            }

            computed = true;
        }
        if (pos+1 < totality.size())
        {
            endedvar = pos+2 >= totality.size();
            return totality[++pos];
        }
        ++pos;
        std::cerr << "setitrsetnpartitions: ended\n";
        endedvar = true;
        valms v;
        v.t = mtset;
        v.seti = new setitrint(-1);
        return v;
    }



    setitrsetnpartitions(setitr* Ain, const int numberofpartitionsin ) : setA{Ain ? Ain->getitrpos(false) : nullptr},
    subsetmaker{Ain ? getsubsetmaker(Ain) : nullptr}, numberofpartitions{numberofpartitionsin}
    {
        generative = true;
        setA->parent->usecount++;
        if (Ain == this)
            std::cerr << "Circular reference in setitrsetnpartitions(); expect segfault\n";
        if (setA)
            reset();
        maxint = subsetmaker->getmaxint();
    }


    ~setitrsetnpartitions()
    {
        setA->parent->usecount--;
        delete setA;
        // for (auto s : subsets)
        // {
            // delete s;
        // }
        // subsets.clear();
        delete subsetmaker;
        // for (auto t : totality) // this is handled by ~setitr() above
            // delete t.seti;
    }
};


class Pset : public set
{
    // std::vector<setitr*> todelete {};
public:

    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto itr = new setitrpowerset(ps[0].seti);
        // todelete.push_back(itr);
        return itr;
    }

    setitr* takemeas(const int idx, const params& ps ) override
    {
        auto itr = new setitrpowerset(ps[0].seti);
        return itr;
    }

    Pset( mrecords* recin ) : set(recin,"Ps", "Powerset")
    {
        valms v {};
        v.t = mtset;
        nps.push_back(std::pair{"set",v});
        bindnamedparams();
    }
    ~Pset() {
        // for (auto s : todelete)
            // delete s;
    }
};

class Permset : public set
{
public:

    setitr* takemeas(const int idx, const params& ps ) override
    {
        setitrmodeone* res {};
        // if (res)
            // for (auto v : res->totality)
                // delete v.seti;

        if (ps.size() == 1)
        {
            auto itr = ps[0].seti->getitrpos(false);
            std::vector<valms> v {};
            bool allint = true;
            int maxint = -1;
            while (!itr->ended())
            {
                v.push_back(itr->getnext());
                allint = allint && v[v.size()-1].t == mtdiscrete; // && v[v.size()-1].v.iv >= 0;
                // if (allint)
                    // maxint = maxint < v[v.size()-1].v.iv ? v[v.size()-1].v.iv : maxint;
            }
            delete itr;
            if (v.size() == 0)
                return new setitrmodeone();
            std::vector<std::vector<int>> ps;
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
                    v2.seti = new setitrmodeone(tot);
                    totalitylocal.push_back(v2);
                }
            else
            {
                for (auto p : ps)
                {
                    std::vector<int> tot {};
                    for (auto i : p)
                        tot.push_back(v[i].v.iv);
                    valms v2;
                    v2.t = mttuple;
                    v2.seti = new setitrtuple<int>(tot);
                    totalitylocal.push_back(v2);
                }
            }

            res = new setitrmodeone(totalitylocal);
            res->generative = true;
            return res;
        }
        std::cerr << "Error in Permset::takemeas\n";
        exit(1);
        return nullptr;;
    }
    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        return this->takemeas(-1,ps);
    }

    Permset( mrecords* recin ) : set(recin,"Perms", "Set of permutation tuples")
    {
        valms v {};
        v.t = mtset;
        nps.push_back(std::pair{"set",v});
        bindnamedparams();
    }
    ~Permset()
    {
        // if (res)
            // for (auto v : res->totality)
                // delete v.seti;
    }
};

/* BELOW Seqset NOT TESTED AND DUPLICATED ALREADY BY Mapset */
class Seqset : public set
{
public:

    setitr* takemeas(const int idx, const params& ps ) override
    {
        if (ps.size() == 2)
        {
            std::vector<valms> v {};
            valms s = ps[1];
            auto itr = s.seti->getitrpos(false);
            while (!itr->ended())
                itr->getnext();
            for (auto i = 0; i < ps[0].v.iv; ++i)
            {
                valms scopy;
                scopy.t = mtset;
                scopy.seti = new setitrmodeone(s.seti->totality);
                v.push_back(scopy);
            }

            delete itr;
            auto sitr = new setitrmodeone(v);
            auto res = new setitrchoicefunctions(sitr);
            return res;
        }
        std::cout << "Error in Seqset::takemeas\n";
        exit(1);
        return nullptr;
    }

    Seqset( mrecords* recin ) : set(recin,"Seqs", "Set of n-length sequences on S")
    {
        valms v1 {};
        v1.t = mtset;
        nps.push_back(std::pair{"cnt",v1});
        valms v2 {};
        v2.t = mtset;
        nps.push_back(std::pair{"set",v2});
        bindnamedparams();
    }
    ~Seqset()
    {
        // if (res)
            // for (auto v : res->totality)
                // delete v.seti;
    }
};


class nWalksvset : public set
{
public:

    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        if (ps.size() == 3)
        {
            std::vector<std::vector<vertextype>> walksvar = walks( ns->g, ns, ps[0].v.iv, ps[1].v.iv, ps[2].v.iv );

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
                walkv.seti = new setitrmodeone(res1);
                walksv.push_back(walkv);
            }
            return new setitrmodeone(walksv);
        }
        std::cout << "Error in nWalksvset::takemeas\n";
        exit(1);
        return nullptr;
    }

    setitr* takemeas(const int idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    nWalksvset( mrecords* recin ) : set(recin,"nWalksvs", "Set of n-length walks starting at first vertex and ending at second")
    {
        valms v1 {};
        v1.t = mtdiscrete;
        nps.push_back(std::pair{"n",v1});
        valms v2 {};
        v2.t = mtdiscrete;
        nps.push_back(std::pair{"v1",v2});
        valms v3 {};
        v3.t = mtdiscrete;
        nps.push_back(std::pair{"v2",v3});
        bindnamedparams();
    }
    ~nWalksvset() {}

};


/*
class Permintset : public set
{
    setitrmodeone* res {};
public:
    setitr* takemeas(const int idx, const params& ps ) override
    {
        // if (res)
        // for (auto v : res->totality)
        // delete v.seti;
        if (ps.size() == 1)
        {
            std::vector<std::vector<int>> perms = getpermutations(ps[0].v.iv);
            std::vector<valms> totalitylocal {};
            for (auto p : perms)
            {
                std::vector<valms> tot {};
                for (auto i : p)
                {
                    valms v3;
                    v3.t = mtdiscrete;
                    v3.v.iv = i;
                    tot.push_back(v3);
                }
                valms v2;
                v2.t = mttuple;
                v2.seti = new setitrmodeone(tot);
                totalitylocal.push_back(v2);
            }

            res = new setitrmodeone(totalitylocal);
            return res;
        }
        std::cout << "Error in Permintset::takemeas\n";
        exit(1);
        return nullptr;;
    }

    Permintset( mrecords* recin ) : set(recin,"Permints", "Set of permutation of ints tuples")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.push_back(std::pair{"maxint",v});
        bindnamedparams();
    }
    ~Permintset()
    {
        if (res)
            for (auto v : res->totality)
                delete v.seti;
    }
};
*/

class Automset : public set
{
public:

    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        setitrmodeone* res {};
        auto morphisms = enumisomorphisms(ns,ns);
        std::vector<valms> totalitylocal {};
        for (auto p : *morphisms) {
            std::vector<int> tot {};
            tot.resize(p.size());
            for (auto i : p)
                tot[i.first] = i.second;
            valms v;
            v.t = mttuple;
            v.seti = new setitrtuple<int>(tot);
            v.seti->usecount++;
            totalitylocal.push_back(v);
        }
        res = new setitrmodeone(totalitylocal);
        res->generative = true;
        res->usecount++;
        return res;
    }

    setitr* takemeas(const int idx, const params& ps) override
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
    setitr* takemeas(const int idx, const params& ps) override
    {
        auto initialsegmentmaker = getsubsegmentmaker(ps[0].seti);
        auto res = initialsegmentmaker->makesubsegment(0,ps[1].v.iv);
        delete initialsegmentmaker;
        // claimsetitr(res);
        return res;
    }
    Stuple( mrecords* recin ) : set(recin,"Sp", "Tuple initial segment")
    {
        valms v;
        v.t = mttuple;
        nps.push_back(std::pair{"tuple",v});
        v.t = mtdiscrete;
        nps.push_back(std::pair{"n",v});
        bindnamedparams();
    }

};

class Subtuple : public set
{
public:
    setitr* takemeas(const int idx, const params& ps) override
    {
        auto s = ps[0].seti;
        auto start = ps[1].v.iv;
        auto stop = ps[2].v.iv;
        auto subsegmentmaker = getsubsegmentmaker(s);
        auto res = subsegmentmaker->makesubsegment(start, stop);
        delete subsegmentmaker;
        return res;
    }
    Subtuple( mrecords* recin ) : set(recin,"Subp", "Tuple subsequence")
    {
        valms v;
        v.t = mttuple;
        nps.push_back(std::pair{"tuple",v});
        v.t = mtdiscrete;
        nps.push_back(std::pair{"m",v});
        v.t = mtdiscrete;
        nps.push_back(std::pair{"n",v});
        bindnamedparams();
    }

};

class Reversetuple : public set
{
public:
    setitr* takemeas(const int idx, const params& ps) override
    {
        auto s = ps[0].seti;
        auto reversemaker = getreversemaker(s);
        auto res = reversemaker->makereverse();
        delete reversemaker;
        return res;
    }
    Reversetuple( mrecords* recin ) : set(recin,"Reversep", "Reverse tuple")
    {
        valms v;
        v.t = mttuple;
        nps.push_back(std::pair{"tuple",v});
        bindnamedparams();
    }

};

class Tallytuple : public set
{
    public:
    setitr* takemeas(const int idx, const params& ps) override
    {
        auto p = ps[0].seti->getitrpos(false);
        auto s = ps[1].v.iv;
        if (s < 0)
        {
            while  (!p->ended())
            {
                auto next = p->getnext().v.iv;
                s = next > s ? next : s;
            }
        }
        if (s < 0)
        {
            std::cerr << "Tallyp called with negative size\n";
            s = 0;
        }
        std::vector<valms> totality;
        totality.resize(s);
        for (auto i = 0; i < s; ++i)
        {
            totality[i].t = mtdiscrete;
            totality[i].v.iv = 0;
        }
        p->reset();
        while (!p->ended())
        {
            auto next = p->getnext().v.iv;
            totality[next].v.iv++;
        }
        delete p;
        auto out = new setitrset(totality);
        return out;
    }
    Tallytuple( mrecords* recin ) : set(recin,"Tallyp", "counts index's number of occurrences in the input setd or tuple")
    {
        valms v;
        v.t = mttuple;
        nps.push_back(std::pair{"tuple",v});
        valms v2;
        v2.t = mtdiscrete;
        nps.push_back(std::pair{"size",v2});
        bindnamedparams();
    }
};

class Flattentuple : public set
{
public:
    setitr* takemeas(const int idx, const params& ps) override
    {
        auto p = ps[0].seti->getitrpos(false);
        auto copies = ps[1].v.bv;
        std::vector<valms> totality {};
        int i = 0;
        while (!p->ended())
        {
            auto next = p->getnext().v.iv;
            if (next > 0)
            {
                valms v;
                v.t = mtdiscrete;
                v.v.iv = i;
                totality.push_back(v);
                for (int n = 1; n < next && copies; ++n)
                {
                    totality.push_back(v);
                }
            }
            ++i;
        }

        delete p;
        auto out = new setitrset(totality);
        return out;
    }
    Flattentuple( mrecords* recin ) : set(recin,"Flattenp", "fills pos n with copies of the nth non-zero value in the input tuple")
    {
        valms v;
        v.t = mttuple;
        nps.push_back(std::pair{"tuple",v});
        valms v2;
        v2.t = mtbool;
        nps.push_back(std::pair{"copies?",v2});
        bindnamedparams();
    }
};

class Vset : public set
{
public:
    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto g = ns->g;
        auto itr = new setitrint(g->dim-1);
        // memset(itr->elts,true,(itr->maxint+1)*sizeof(bool));
        for (int i = 0; i < g->dim; ++i)
            itr->elts[i] = true;
        itr->computed = false;
        itr->reset();
        return itr;
    }

    setitr* takemeas(const int idx, const params& ps) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Vset( mrecords* recin ) : set(recin,"V", "Graph vertices set") {}
};

class Eset : public set
{
public:
    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        // auto itr = new setitredges(ns->g);
        auto itr = new setitrint2dsymmetric( ns->dim, ns->g->adjacencymatrix );
        return itr;
    }

    setitr* takemeas(const int idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Eset( mrecords* recin ) : set(recin,"E", "Graph edges set") {}

};

class nEset : public set
{
public:
    // graphtype* ginv;

    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto g = ns->g;
        auto ginv = new graphtype(g->dim);
        for (int i = 0; i < g->dim; ++i)
        {
            ginv->adjacencymatrix[i*g->dim + i] = false;
            for (int j = i+1; j < g->dim; ++j)
            {
                bool val = !g->adjacencymatrix[i*g->dim + j];
                ginv->adjacencymatrix[i*g->dim + j] = val;
                ginv->adjacencymatrix[j*g->dim + i] = val;
            }
        }
        // ginv->adjacencymatrix[(g->dim-1)*g->dim + g->dim-1] = false;
        // auto itr = new setitredges(ginv);
        auto itr = new setitrint2dsymmetric( ginv->dim, ginv->adjacencymatrix );
        delete ginv;
        return itr;
    }

    setitr* takemeas(const int idx, const params& ps ) override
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
    setitr* takemeas(const int idx, const params& ps ) override
    {
        if (ps.size() == 2)
        {
            auto size = ps[1].v.iv;
            auto setA = ps[0].seti;
            // f[idx] = new setitrsizedsubset(setA,size );
            // if (setA == f)
                // std::cout << "Circular reference in Sizedsubset\n";
            // return f[idx];
            auto f = new setitrsizedsubset(setA,size);
            return f;
        }
        std::cout << "Error in Sizedsubset::takemeas\n";
        return nullptr;
    }

    Sizedsubset( mrecords* recin ) : set(recin,"Sizedsubset", "Sized subset")
    {
        valms v;
        v.t = mtset;
        nps.push_back(std::pair{"set",v});
        v.t = mtdiscrete;
        nps.push_back(std::pair{"size",v});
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
    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto setA = ps[0].seti;
        auto f = new setitrsetpartitions(setA);
        return f;
    }

    setitr* takemeas(const int idx, const params& ps ) override
    {
        auto setA = ps[0].seti;
        auto f = new setitrsetpartitions(setA);
        return f;
    }

    Setpartitionset( mrecords* recin ) : set(recin,"Setpartition", "Set partitions")
    {
        valms v;
        v.t = mtset;
        nps.push_back(std::pair{"set",v});
        bindnamedparams();
    }
    ~Setpartitionset() {}
};


class Setnpartitionset : public set
{
public:
    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        if (ps.size() == 2)
        {
            auto setA = ps[0].seti;
            auto s = ps[1].v.iv;
            auto f = new setitrsetnpartitions(setA,s);
            return f;
        }
        std::cerr << "Error in Setnpartitionset::takemeas\n";
        return nullptr;
    }

    setitr* takemeas(const int idx, const params& ps ) override
    {
        if (ps.size() == 2)
        {
            auto setA = ps[0].seti;
            auto s = ps[1].v.iv;
            auto f = new setitrsetnpartitions(setA,s);
            return f;
        }
        std::cerr << "Error in Setnpartitionset::takemeas\n";
        return nullptr;
    }

    Setnpartitionset( mrecords* recin ) : set(recin,"Setnpartitions", "Partition set into n partitions")
    {
        valms v;
        v.t = mtset;
        nps.push_back(std::pair{"set",v});
        valms v2;
        v2.t = mtdiscrete;
        nps.push_back(std::pair{"size",v2});
        bindnamedparams();
    }
    ~Setnpartitionset()
    {
        //        delete f;
    }
};

class nwisecrit : public crit {

public:
    bool combine( bool b1, bool b2 ) {return b1 && b2;}

    bool takemeas(neighborstype* ns, const params& ps ) override
    {
        itrpos* itr = ps[0].seti->getitrpos(false);
        std::string op = *ps[1].v.rv;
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
          int n = 2;
//        if (found && fo == formulaoperator::fomeet) {
            n = ps[2].v.iv;
//        } else if (found && fo == formulaoperator::fodisjoint) {
//            n = 2;
//        } else
//            std::cout << "Unknown op '"<< op << "' passed to nwisec\n";
        const int min = ps[3].v.iv;
        const int max = -min;

        while (!itr->ended()) {
            auto t = itr->getnext().t;
            if (t != mtset && t != mttuple) {
                std::cerr << "nwisec requires set or tuple type set elements; expect segfault\n";
                exit(1);
            }
        }
        int sz = itr->parent->totality.size();

        std::vector<int> subsets {};
        enumsizedsubsets(0,n,nullptr,0,sz,&subsets);
        const int l = subsets.size()/n;

        bool res = true;
        int j = 0;
        while (res && j < l) {
            std::vector<setitr*> subset {};
            subset.resize(n);
            for (auto i = 0; i < n; i++)
                subset[i] = itr->parent->totality[subsets[j*n + i]].seti;
            auto abstractsetops = getsetitrpluralops( subset );
            if (fo == formulaoperator::fomeet)
                if (max > 0)
                    res = combine( res, abstractsetops->setopunioncount( max, formulaoperator::founion ) >= max );
                else
                    res = combine( res, abstractsetops->setopintersectioncount( min, formulaoperator::fointersection) >= min );
            else
                if (max > 0)
                    res = combine( res, abstractsetops->setopunioncount( max, formulaoperator::founion ) < max );
                else
                    res = combine( res, abstractsetops->setopintersectioncount( min, formulaoperator::fointersection) < min );
            delete abstractsetops;
            ++j;
        }
        delete itr;
        return res;
    }
    bool takemeas( const int idx, const params& ps ) {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    nwisecrit( mrecords* recin ) : crit(recin, "nwisec", "n-wise set op holds/is nonempty") {
        valms v;
        v.t = mtset;
        nps.push_back(std::pair{"set",v});
        valms v2;
        v2.t = mtstring;
        nps.push_back(std::pair{"op",v2});
        valms v3;
        v3.t = mtdiscrete;
        nps.push_back(std::pair{"n",v3});
        valms v4;
        v4.t = mtdiscrete;
        nps.push_back(std::pair{"min/max",v4});
        bindnamedparams();
    }
};

/*
class pairwisecrit : public nwisecrit
{
public:

    bool takemeas( neighborstype* ns, const params& ps ) override {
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


class NNset : public set
{
public:
    // std::vector<setitrint*> f {};
    setitr* takemeas(const int idx, const params& ps ) override
    {
//        delete f;
        if (ps.size() == 1)
        {
            // if (f.size() <= idx)
                // f.resize(idx+1);
            int size = ps[0].v.iv;
            // f[idx] = new setitrint(size-1);
            // return f[idx];
            auto f = new setitrint(size-1);
            return f;
        }
        std::cout << "Error in NNset::takemeas\n";
        return nullptr;
    }

    NNset( mrecords* recin ) : set(recin,"NN", "Natural numbers finite set")
    {
        valms v;
        v.t = mtdiscrete;
        nps.push_back(std::pair{"n",v});
        bindnamedparams();
    }
};

class Nullset : public set
{
    public:
    setitrint* itr;
    setitr* takemeas(const int idx) override
    {
        return itr;
    }

    setitr* takemeas(const int idx, const params& ps) override
    {
        return itr;
    }

    Nullset( mrecords* recin ) : set(recin,"Nulls", "Null (empty) set"), itr{new setitrint(-1)} {}
    ~Nullset() {
        delete itr;
    }
};

class SubgraphsonUset : public set {
    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        // to do (not yet incorporated into factory
    }
    setitr* takemeas(const int idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    SubgraphsonUset( mrecords* recin ) : set(recin, "SubgraphsonU", "Subgraphs on a vertex set U set") {
        valms v;
        v.t = mtset;
        nps.push_back(std::pair{"U",v});
        bindnamedparams();
    }


};

class SubgraphsonDset : public set {
    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        // to do
    }
    setitr* takemeas(const int idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    SubgraphsonDset( mrecords* recin ) : set(recin, "SubgraphsonD", "Subgraphs on an edge set D set") {
        valms v;
        v.t = mtset;
        nps.push_back(std::pair{"U",v});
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
    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        return nullptr; // un-implemented
    }
    setitr* takemeas(const int idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    InducedSubgraphsset( mrecords* recin ) : set(recin, "InducedSubgraphss", "set of induced subgraphs") {}
};

inline void extendverticestocomponent( graphtype* g, neighborstype* ns, bool* vertices )
{
    const int dim = g->dim;
    bool changed = true;
    bool* donevertices = new bool[dim];
    memset(donevertices,0,sizeof(bool)*dim);
    while (changed)
    {
        changed = false;
        for (int i=0; i < dim; ++i)
        {
            if (vertices[i] && !donevertices[i]) {
                for (int j = 0; j < ns->degrees[i]; ++j )
                {
                    const int v = ns->neighborslist[i*dim + j];
                    changed = changed || !vertices[v];
                    vertices[v] = true;
                }
                donevertices[i] = true;
            }
        }
    }
    delete donevertices;
}

class Componentsset : public set
// Diestel p 12
{
public:
    setitr* takemeas( neighborstype* ns, const params& ps ) override
    {
        auto g = ns->g;
        setitrint* verticesset = new setitrint(g->dim-1);
        const int dim = g->dim;
        bool* vertices = new bool[dim];
        memset(vertices,0,sizeof(bool)*dim);
        std::vector<valms> tot {};
        for (int i = 0; i < dim; )
        {
            auto itr = verticesset->getitrpos(true);
            setitrsubset* component = new setitrsubset(itr);
            memset(component->itrint->elts,0, sizeof(bool)*dim);
            component->itrint->elts[i] = true;
            extendverticestocomponent(g,ns,component->itrint->elts);
            for (int j = 0; j < dim; ++j)
                vertices[j] = vertices[j] || component->itrint->elts[j];
            valms v;
            v.t = mtset;
            v.seti = component;
            tot.push_back(v);
            ++i;
            while (vertices[i] && i < dim)
                ++i;
            // delete itr; since it seg faults
        }
        delete vertices;
        return new setitrmodeone(tot);
    }
    setitr* takemeas(const int idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Componentsset( mrecords* recin ) : set(recin, "Componentss", "set of graph components") {}
};

class Maxconnectedgmeas : public gmeas
{

};

class Closuregmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override {
        int dim = ns->dim;
        auto gout = new graphtype(dim);
        copygraph(ns->g,gout);
        auto nsout = new neighborstype(gout);
        bool changed = true;
        while (changed)
        {
            changed = false;
            for (int i = 0; i < dim; ++i)
                for (int j = i+1; j < dim; ++j)
                    if (!gout->adjacencymatrix[i*dim + j] && nsout->degrees[i] + nsout->degrees[j] >= dim)
                    {
                        gout->adjacencymatrix[i*dim+j] = true;
                        gout->adjacencymatrix[j*dim+i] = true;
                        changed = true;
                    }
            if (changed)
                nsout->computeneighborslist();
        }
        return nsout;
    }

    neighborstype* takemeas(const int idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Closuregmeas( mrecords* recin ) : gmeas(recin,"Closureg", "closure of the graph") {}
};

inline neighborstype* pathsubgraphaddedges( graphtype* gout, std::vector<vertextype> vv) {
    auto dim = gout->dim;
    memset(gout->adjacencymatrix,false,dim*dim*sizeof(bool));
    for (int i = 0; i+1 < dim; ++i)
    {
        gout->adjacencymatrix[i*dim + i+1] = true;
        gout->adjacencymatrix[(i+1)*dim + i] = true;
    }
    return new neighborstype(gout);
}

inline void inducedsubgraphedges( graphtype& g, std::vector<vertextype> vv, const graphtype* gout) {
    auto dim = gout->dim;
    auto dimg = g.dim;
    if (dim == 0)
        return;
    memset(gout->adjacencymatrix,false,dim*dim*sizeof(bool));
    for (int i = 0; i+1 < dim; ++i)
        for (int j = i+1; j < dim; ++j)
        {
            gout->adjacencymatrix[i*dim + j] = g.adjacencymatrix[vv[i]*dimg + vv[j]];
            gout->adjacencymatrix[j*dim + i] = g.adjacencymatrix[vv[j]*dimg + vv[i]];
        }
}

inline void inducedsubgraphvertices( const graphtype& g, const std::vector<valms>& vv,
    std::vector<vertextype>& vout, graphtype* gout ) {

    int dimg = g.dim;
    int dim = vv.size();
    if (dim >= 1)
    {
        int* vmap = (int*)(malloc(dim*sizeof(int)));
        int i = 0;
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
        for (int i = 0; i < dim; ++i)
            vout.push_back(vmap[i]);
        delete vmap;
    } else {
        vout.clear();
    }
}

inline void subgraphvertices( const graphtype& g, const std::vector<valms>& vv,
    std::vector<vertextype>& vout, graphtype* gout ) {

    int dimg = g.dim;
    int dim = vv.size();
    if (dim >= 1)
    {
        int* vmap = (int*)(malloc(dim*sizeof(int)));
        int i = 0;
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
        for (int i = 0; i < dim; ++i)
            vout.push_back(vmap[i]);
        delete vmap;
    } else {
        vout.clear();
    }
}

inline void subgraphedges( const graphtype& g, const std::vector<vertextype>& vmap, std::vector<std::pair<int,int>>& eout, const graphtype* gout) {
    auto dim = gout->dim;
    auto dimg = g.dim;
    memset(gout->adjacencymatrix,false,dim*dim*sizeof(bool));
    std::vector<vertextype> vinv;
    vinv.resize(dimg);
    for (int i = 0; i < vmap.size(); ++i)
        vinv[vmap[i]] = i;
    for (int k = 0; k < eout.size(); ++k)
    {
        gout->adjacencymatrix[vinv[eout[k].first]*dim + vinv[eout[k].second]] = true; // g.adjacencymatrix[eout[k].first*dim + eout[k].second];
        gout->adjacencymatrix[vinv[eout[k].second]*dim + vinv[eout[k].first]] = true; // g.adjacencymatrix[eout[k].second*dim + eout[k].first];
    }

}


class Contractiongmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override {
        auto gin = ns->g;
        auto U = ps[0].seti->getitrpos(false);
        std::vector<valms> vv {};
        for (int i = 0; i < gin->dim; ++i)
        {
            valms v;
            v.t = mtdiscrete;
            v.v.iv = i;
            vv.push_back(v);
        }
        valms vbase;
        bool found = false;
        while (!U->ended())
        {
            auto v = U->getnext();
            if (!found)
            {
                vbase = v;
                found = true;
            }
            if (v.t == mtstring)
            {
                for (auto n =0; n < gin->vertexlabels.size(); ++n)
                    if (gin->vertexlabels[n] == *v.v.rv)
                        vv[n].v.iv = -1; // marked for deletion

            } else
                vv[v.v.iv].v.iv = -1; // marked for deletion
        }
        delete U;
        if (!found)
            return ns;
        std::vector<vertextype> vv2 {};
        for (int i = vv.size()-1; i >= 0; --i)
            if (vv[i].v.iv == -1)
            {
                vv2.push_back(i);
                vv.erase(vv.begin() + i);
            }

        std::vector<vertextype> vout;
        vv.push_back(vbase);
        int dim = vv.size();
        auto gout = new graphtype(dim);
        inducedsubgraphvertices(*gin,vv,vout,gout);
        inducedsubgraphedges(*gin,vout, gout);
        if (gin->vertexlabels.size() == gin->dim)
        {
            gout->vertexlabels.resize(dim);
            std::string conglomerate {};
            for (auto v : vv2)
                conglomerate = gin->vertexlabels[v] + conglomerate;
            gout->vertexlabels[dim - 1] = conglomerate;
        }

        vv.pop_back();
        for (auto u : vv2) {
            for (int i = 0; i < vv.size(); ++i)
                if (gin->adjacencymatrix[u*gin->dim + vv[i].v.iv])
                {
                    gout->adjacencymatrix[dim*(dim - 1) + i] = true;
                    gout->adjacencymatrix[dim*i + (dim - 1)] = true;
                }
        }

        auto nsout = new neighborstype(gout);
        return nsout;
    }

    neighborstype* takemeas(const int idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Contractiongmeas( mrecords* recin ) : gmeas(recin,"Contractiong", "Contraction of the graph by given set of sets of vertices")
    {
        valms v;
        v.t = mtset;
        nps.push_back(std::pair{"U",v});
        bindnamedparams();
    }
};


class Edgesset : public set {
public:
    setitr* takemeas(neighborstype* ns, const params& ps ) override {
        int dim = ns->g->dim;
        auto gtemp = new graphtype(dim);
        copygraph(ns->g,gtemp);
        auto itr = ps[0].seti->getitrpos(false);
        bool* negvertices = new bool[dim];
        // memset(negvertices,true,sizeof(bool)*dim);
        for (int i = 0; i < dim; ++i)
            negvertices[i] = true;
        while (!itr->ended()) {
            auto v = itr->getnext().v.iv;
            negvertices[v] = false;
        }
        for (auto i = 0; i < dim; ++i) {
            if (negvertices[i]) {
                for (auto j = 0; j < dim; ++j) {
                    gtemp->adjacencymatrix[i*dim+j] = false;
                    gtemp->adjacencymatrix[j*dim+i] = false;
                }
            }
        }
        delete itr;
        auto out = new setitrint2dsymmetric( gtemp->dim, gtemp->adjacencymatrix );
        // auto out = new setitredges(gtemp);
        return out;
    }
    setitr* takemeas(const int idx, const params& ps ) override {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Edgesset( mrecords* recin ) : set(recin, "Edgess", "Edges associated with the given set of vertices") {
        valms v;
        v.t = mtset;
        nps.push_back(std::pair{"U",v});
        bindnamedparams();
    }
};


class GraphonVEgmeas : public gmeas
{
public:
    neighborstype* takemeas(const int idx, const params& ps ) override
    {
        auto Upos = ps[0].seti->getitrpos(false);
        auto Fpos = ps[1].seti->getitrpos(false);
        int dim = Upos->getsize();
        auto gout = new graphtype(dim);
        int i = 0;
        gout->vertexlabels.resize(dim);
        auto vlabel = new std::string;
        while (!Upos->ended())
        {
            mtconverttostring(Upos->getnext(),vlabel);
            gout->vertexlabels[i++] = *vlabel;
        }
        memset(gout->adjacencymatrix,false,dim*dim*sizeof(bool));
        delete vlabel;
        vertextype v1, v2;
        std::string* vout1 = new std::string;
        std::string* vout2 = new std::string;
        while (!Fpos->ended())
        {
            auto pairitr = Fpos->getnext().seti->getitrpos(false);
            if (pairitr->getsize() != 2)
                std::cout << "Error non edge in set passed to GraphonVEg: set size is " << pairitr->getsize() << ", not 2\n";
            else
            {
                auto v1label = pairitr->getnext();
                auto v2label = pairitr->getnext();
                v1 = -1;
                v2 = -1;
                mtconverttostring(v1label,vout1);
                mtconverttostring(v2label,vout2);
                for (int i = 0; i < dim; ++i)
                {
                    if (gout->vertexlabels[i] == *vout1)
                    {
                        v1 = i;
                    } else
                        if (gout->vertexlabels[i] == *vout2)
                        {
                            v2 = i;
                        }
                }
                if (0 <= v1 && v1 < dim && 0 <= v2 && v2 < dim)
                {
                    gout->adjacencymatrix[v1*dim + v2] = true;
                    gout->adjacencymatrix[v2*dim + v1] = true;
                }
            }
            delete pairitr;
        }
        delete vout1;
        delete vout2;
        delete Upos;
        delete Fpos;
        neighborstype* out = new neighborstype(gout);
        return out;
    }
    GraphonVEgmeas( mrecords* recin ) : gmeas(recin,"GraphonVEg", "graph on given vertices and edges")
    {
        valms v1;
        valms v2;
        v1.t = mtset;
        v2.t = mtset;
        nps.push_back(std::pair{"U",v1});
        nps.push_back(std::pair{"F",v2});
        bindnamedparams();
    }
};



class SubgraphonUgmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto Upos = ps[0].seti->getitrpos(false);
        std::vector<valms> vv {};
        while (!Upos->ended())
            vv.push_back(Upos->getnext());
        auto g = ns->g;
        graphtype* gout = new graphtype(vv.size());
        std::vector<vertextype> vout;
        inducedsubgraphvertices(*g,vv,vout,gout);
        inducedsubgraphedges(*g,vout, gout);
        delete Upos;
        return new neighborstype(gout);
    }
    neighborstype* takemeas(const int idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    SubgraphonUgmeas( mrecords* recin ) : gmeas(recin,"SubgraphonUg", "Induced subgraph on given vertices")
    {
        valms v1;
        v1.t = mtset;
        nps.push_back(std::pair{"U",v1});
        bindnamedparams();
    }
};

class SubgraphonVEgmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto Vpos = ps[0].seti->getitrpos(false);
        auto Epos = ps[1].seti->getitrpos(false);
        std::vector<valms> vv {};
        while (!Vpos->ended())
            vv.push_back(Vpos->getnext());
        std::vector<std::pair<vertextype,vertextype>> ee {};
        while (!Epos->ended())
        {
            auto pairitr = Epos->getnext().seti->getitrpos(false);
            if (pairitr->getsize() != 2)
                std::cout << "Error non edge in set passed to SubgraphonVEg\n";
            else
            {
                ee.push_back({pairitr->getnext().v.iv, pairitr->getnext().v.iv});
            }
            delete pairitr;
        }
        auto g = ns->g;
        graphtype* gout = new graphtype(vv.size());
        std::vector<vertextype> vout;
        subgraphvertices(*g,vv,vout,gout);
        subgraphedges(*g,vout,ee, gout);
        delete Vpos;
        delete Epos;
        return new neighborstype(gout);
    }
    neighborstype* takemeas(const int idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    SubgraphonVEgmeas( mrecords* recin ) : gmeas(recin,"SubgraphonVEg", "Subgraph on given vertices and edges")
    {
        valms v1;
        v1.t = mtset;
        nps.push_back(std::pair{"H",v1});
        valms v2;
        v2.t = mtset;
        nps.push_back(std::pair{"F",v2});
        bindnamedparams();
    }
};


class Gpathsset : public set
{
public:
    setitr* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto g = ns->g;
        std::vector<std::vector<vertextype>> out;
        pathsbetweentuples(g,ns,ps[0].v.iv,ps[1].v.iv, out);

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
            std::vector<vertextype> vout;
            inducedsubgraphvertices(*g,vv,vout, pathg);
            pathsubgraphaddedges(pathg,p);

            auto pathns = new neighborstype(pathg);
            valms u;
            u.t = mtgraph;
            u.v.nsv = pathns;
            temp.push_back(u);
        }
        return new setitrmodeone(temp);
    }
    setitr* takemeas(const int idx, const params& ps ) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Gpathsset( mrecords* recin ) : set(recin,"Gpathss", "Graphs of paths between two vertices")
    {
        valms v;
        v.t = mtdiscrete;
        nps.push_back(std::pair{"v1",v});
        nps.push_back(std::pair{"v2",v});
        bindnamedparams();
    }
};



class Ggmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        std::vector<std::string> tempstrv {};
        tempstrv.push_back(*ps[0].v.rv);
        auto g = igraphstyle(tempstrv);
        auto out = new neighbors(g);
        return out;
    }
    neighborstype* takemeas(const int idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    Ggmeas( mrecords* recin ) : gmeas(recin,"Gg", "Graph on given string")
    {
        valms v1;
        v1.t = mtstring;
        nps.push_back(std::pair{"s",v1});
        bindnamedparams();
    }
};

class Kgmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto dim = ps[0].v.iv;
        auto g = new graphtype(dim);
        for (int i = 0; i < dim; ++i)
        {
            g->adjacencymatrix[i*dim + i] = false;
            for (int j = i+1; j < dim; ++j)
            {
                g->adjacencymatrix[i*dim + j] = true;
                g->adjacencymatrix[j*dim + i] = true;
            }
        }
        auto out = new neighbors(g);
        return out;
    }
    neighborstype* takemeas(const int idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    Kgmeas( mrecords* recin ) : gmeas(recin,"Kg", "Complete graph on n vertices")
    {
        valms v1;
        v1.t = mtdiscrete;
        nps.push_back(std::pair{"n",v1});
        bindnamedparams();
    }
};

class Igmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto dim = ps[0].v.iv;
        auto g = new graphtype(dim);
        memset(g->adjacencymatrix,false,dim*dim*sizeof(bool));
        auto out = new neighbors(g);
        return out;
    }
    neighborstype* takemeas(const int idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    Igmeas( mrecords* recin ) : gmeas(recin,"Ig", "Independent graph on n vertices")
    {
        valms v1;
        v1.t = mtdiscrete;
        nps.push_back(std::pair{"n",v1});
        bindnamedparams();
    }
};

class Cgmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto dim = ps[0].v.iv;
        if (dim < 3)
        {
            std::cerr << "Cg: n must be at least 3" << std::endl;
            dim = 3;
        }
        auto g = new graphtype(dim);
        memset(g->adjacencymatrix,false,dim*dim*sizeof(bool));
        for (int i = 0; i+1 < dim; ++i)
        {
            g->adjacencymatrix[i*dim + i + 1] = true;
            g->adjacencymatrix[(i+1)*dim + i] = true;
        }
        g->adjacencymatrix[(dim-1)*dim + 0] = true;
        g->adjacencymatrix[0 + dim-1] = true;
        auto out = new neighbors(g);
        return out;
    }
    neighborstype* takemeas(const int idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    Cgmeas( mrecords* recin ) : gmeas(recin,"Cg", "Cyclic graph on n vertices")
    {
        valms v1;
        v1.t = mtdiscrete;
        nps.push_back(std::pair{"n",v1});
        bindnamedparams();
    }
};

class pPartitegmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto pitrpos = ps[0].seti->getitrpos(false);

        std::vector<std::vector<vertextype>> vv {};

        int dim = 0;
        while (!pitrpos->ended())
        {
            auto psize = pitrpos->getnext().v.iv;
            std::vector<vertextype> v(psize);
            std::iota(v.begin(), v.end(), dim);
            vv.push_back(v);
            dim += psize;
        }
        auto g = new graphtype(dim);
        memset(g->adjacencymatrix,false,dim*dim*sizeof(bool));
        for (int i = 0; i < vv.size(); ++i)
            for (int j = i+1; j < vv.size(); ++j)
                for (auto v1 : vv[i])
                    for (auto v2 : vv[j])
                    {
                        g->adjacencymatrix[v1*dim + v2] = true;
                        g->adjacencymatrix[v2*dim + v1] = true;
                    }
        auto out = new neighborstype(g);
        delete pitrpos;
        return out;
    }
    neighborstype* takemeas(const int idx, const params& ps ) override
    {
        return takemeas(nullptr,ps);
    }
    pPartitegmeas( mrecords* recin ) : gmeas(recin,"pPartiteg", "st(p)-partite graph on p[0],p[1],... vertices")
    {
        valms v1;
        v1.t = mttuple;
        nps.push_back(std::pair{"p",v1});
        bindnamedparams();
    }
};


class TupletoSet : public set
{
    setitrmodeone* itr {};
    public:
    setitr* takemeas(const int idx, const params& ps) override
    {
        if (setitrtuple<int>* s = dynamic_cast<setitrtuple<int>*>(ps[0].seti))
        {
            setitr* res;
            if (!s->computed)
                s->compute();
            int maxelt = -1;
            for (int i = 0; i < s->length; ++i)
                maxelt = maxelt < s->elts[i] ? s->elts[i] : maxelt;

            bool* elts = new bool[maxelt+1];
            memset(elts,false,(maxelt+1)*sizeof(bool));
            for (auto i = 0; i < s->length; ++i)
                elts[s->elts[i]] = true;
            res = new setitrint(maxelt,elts);

            return res;
        } else // ... add support for boolean and continuous tuples
            if (setitrtuple<double>* s = dynamic_cast<setitrtuple<double>*>(ps[0].seti))
            {
                setitr* res;
                if (!s->computed)
                    s->compute();
                std::vector<valms> totality {};
                auto r = s->getitrpos(false);
                while (!r->ended())
                {
                    totality.push_back(r->getnext());
                }
                res = new setitrmodeone(totality);
                delete r;
                return res;
            }

        if (ps[0].t == mtset || ps[0].t == mttuple)
            return ps[0].seti;
        std::cerr << "Error in TupletoSet::takemeas: dynamic cast error, wrong type passed\n";
        exit(1);

    }

    TupletoSet( mrecords* recin ) : set(recin, "TupletoSet", "Converts a tuple to a set")
    {
        valms v {};
        v.t = mttuple;
        nps.push_back(std::pair{"tuple",v});
        bindnamedparams();
    }
};

class toInttally : public tally
{public: int takemeas(const int idx, const params& ps) override
    {LONGINT out; mtconverttodiscrete(ps[0],out); return out;}
    toInttally( mrecords* recin ) : tally(recin, "toInt", "Converts a value to an int value")
    {valms v {}; v.t = mtcontinuous; nps.push_back(std::pair{"input",v}); bindnamedparams();}};

class toRealmeas : public meas
{public: double takemeas(const int idx, const params& ps) override
    {double out; mtconverttocontinuous(ps[0],out); return out;}
    toRealmeas( mrecords* recin ) : meas(recin, "toReal", "Converts a value to a real (continuous) value")
    { valms v {}; v.t = mtdiscrete; nps.push_back(std::pair{"input",v}); bindnamedparams();}};

class toBoolcrit : public crit
{public: bool takemeas(const int idx, const params& ps) override
    {bool out; mtconverttobool(ps[0],out); return out;}
    toBoolcrit( mrecords* recin ) : crit(recin, "toBool", "Converts a value to a boolean value")
    {valms v {}; v.t = mtdiscrete; nps.push_back(std::pair{"input",v}); bindnamedparams();}};

class roundtally : public tally
{public: int takemeas(const int idx, const params& ps) override
{LONGINT out; mtroundtodiscrete(ps[0],out); return out;}
    roundtally( mrecords* recin ) : tally(recin, "round", "Rounds a value to nearest int")
{valms v {}; v.t = mtcontinuous; nps.push_back(std::pair{"input",v}); bindnamedparams();}};


class Pathsset : public set
{
public:

    setitr* takemeas(neighborstype* ns, const params& ps) override
    {
        auto g = ns->g;
        auto res = new setitrpaths(g,ns,ps[0].v.iv,ps[1].v.iv);
        return res;
    }


    setitr* takemeas(const int idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Pathsset( mrecords* recin ) : set(recin,"Pathss", "Paths between two vertices set (ordered)")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.push_back(std::pair{"v1",v});
        nps.push_back(std::pair{"v2",v});
        bindnamedparams();
    }
};

/* Obsolete because it is much slower than Shortpathp
class Pathtuple : public set
{
public:

    setitr* takemeas(neighborstype* ns, const params& ps) override
    {
        auto g = ns->g;
        std::vector<vertextype> path {};
        pathbetweentuple(g,ns,ps[0].v.iv,ps[1].v.iv,path);
        return new setitrtuple<int>(path);
    }


    setitr* takemeas(const int idx, const params& ps) override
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

    setitr* takemeas(neighborstype* ns, const params& ps) override
    {
        auto g = ns->g;
        std::vector<vertextype> path {};
        shortpathbetweentuple(g,ns,ps[0].v.iv,ps[1].v.iv,path);
        return new setitrtuple<int>(path);
    }


    setitr* takemeas(const int idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Pathtuple( mrecords* recin ) : set(recin,"Pathp", "One path between two vertices of shortest length tuple")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.push_back(std::pair{"v1",v});
        nps.push_back(std::pair{"v2",v});
        bindnamedparams();
    }
};


class Pathsusingvsetset : public set
{
public:

    setitr* takemeas(neighborstype* ns, const params& ps) override
    {
        itrpos* vsitr = ps[2].seti->getitrpos(false);
        std::vector<vertextype> vs {};
        vs.push_back(ps[0].v.iv);
        vs.push_back(ps[1].v.iv);
        while (!vsitr->ended())
            vs.push_back(vsitr->getnext().v.iv);
        auto subns = new neighborstype(findedgesgivenvertexset(ns->g,vs));

        delete vsitr;
        auto res = new setitrpaths(subns->g,subns,ps[0].v.iv,ps[1].v.iv);
        return res;
    }


    setitr* takemeas(const int idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Pathsusingvsetset( mrecords* recin ) : set(recin,"Pathsusingvsets", "Paths between two vertices using only vertices in set")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.push_back(std::pair{"v1",v});
        nps.push_back(std::pair{"v2",v});
        v.t = mtset;
        nps.push_back(std::pair{"vs",v});
        bindnamedparams();
    }
};

class Pathsusingesetset : public set
{
public:

    setitr* takemeas(neighborstype* ns, const params& ps) override
    {
        itrpos* esitr = ps[2].seti->getitrpos(false);
        std::vector<std::pair<vertextype,vertextype>> es {};
        while (!esitr->ended())
        {
            itrpos* eitr = esitr->getnext().seti->getitrpos(false);
            es.push_back({eitr->getnext().v.iv,eitr->getnext().v.iv});
            delete eitr;
        }
        auto subns = new neighborstype(findedgesgivenedgeset(ns->g,es));

        delete esitr;
        auto res = new setitrpaths(subns->g,subns,ps[0].v.iv,ps[1].v.iv);
        return res;
    }


    setitr* takemeas(const int idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Pathsusingesetset( mrecords* recin ) : set(recin,"Pathsusingesets", "Paths between two vertices using only edges in set")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.push_back(std::pair{"v1",v});
        nps.push_back(std::pair{"v2",v});
        v.t = mtset;
        nps.push_back(std::pair{"es",v});
        bindnamedparams();
    }
};


class Epathsset : public set
{
public:

    setitr* takemeas(neighborstype* ns, const params& ps) override
    {
        auto g = ns->g;
        std::vector<std::vector<vertextype>> vpath {};
        pathsbetweentuples(g,ns,ps[0].v.iv,ps[1].v.iv, vpath);
        std::vector<valms> res {};
        for (auto path : vpath)
        {
            std::vector<valms> epath {};
            for (int i = 0; i < path.size()-1; ++i)
            {
                valms v;
                v.t = mtset;
                if (path[i] <path[i+1])
                    v.seti = new setitrintpair( path[i], path[i+1]);
                else
                    v.seti = new setitrintpair( path[i+1], path[i]);
                epath.push_back(v);
            }
            valms u;
            u.t = mtset;
            u.seti = new setitrmodeone(epath);
            res.push_back(u);
        }

        return new setitrmodeone(res);
    }


    setitr* takemeas(const int idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Epathsset( mrecords* recin ) : set(recin,"Epathss", "Edge paths between two vertices")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.push_back(std::pair{"v1",v});
        nps.push_back(std::pair{"v2",v});
        bindnamedparams();
    }
};


class Cyclesvset : public set
{
public:
    setitr* takemeas(neighborstype* ns, const params& ps) override
    {
        auto res = new setitrcyclesv(ns->g,ns,ps[0].v.iv);
        return res;
    }
    setitr* takemeas(const int idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }
    Cyclesvset( mrecords* recin ) : set(recin,"Cyclesvs", "Cycles from a vertex")
    {
        valms v {};
        v.t = mtdiscrete;
        nps.push_back(std::pair{"v",v});
        bindnamedparams();
    }

};

class Cyclesset : public set
{
public:

    setitr* takemeas(neighborstype* ns, const params& ps) override
    {
        auto res = new setitrcycles(ns->g,ns);
        return res;
    }

    setitr* takemeas(const int idx, const params& ps) override
    {
        neighborstype* ns = (*rec->nsptrs)[idx];
        return takemeas(ns,ps);
    }

    Cyclesset( mrecords* recin ) : set(recin,"Cycless", "All cycles") {}

};


class Complementgmeas : public gmeas
{
public:
    neighborstype* takemeas(neighborstype* ns, const params& ps ) override
    {
        auto gcomplement = graphcomplement(ns->g,ns);
        auto res = new neighborstype(gcomplement);
        return res;
    }
    neighborstype* takemeas(const int idx, const params& ps) override
    {
        auto ns = (*rec->nsptrs)[idx];
        return this->takemeas(ns,ps);
    }
    Complementgmeas( mrecords* recin ) : gmeas(recin, "Complementg", "Complement of a graph") {}
};

class nCyclesset : public set
{ // not yet included, as it is not done
public:

    setitr* takemeas(const int idx, const params& ps) override
    {
        auto g = (*rec->gptrs)[idx];
        neighborstype* ns = (*rec->nsptrs)[idx];
        auto res = new setitrcycles(g,ns);
        return res;
    }

    nCyclesset( mrecords* recin ) : set(recin,"nCycless", "All cycles of length n") {}

};




#endif //AMEAS_H
