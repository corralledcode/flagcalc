//
// Created by peterglenn on 7/15/24.
//

#ifndef MATH_H
#define MATH_H

#include <map>
#include <string>
#include "../mathfn.h"
#include <cmath>
#include <sstream>
#include <cstring>
#include <string>
#include <functional>
#include <numeric>
#include <regex>

#include "../graphio.h"
// #include "config.h"
// #include "graphs.h" already included by graphio.h
#include <bit>      // std::countr_zero, std::popcount (C++20)
#include <cstdint>
#include <memory>
#include <vector>
#include "../setitr/setitr_derived0.h"
#include "../setitr/setitr_fast.h"
#include "../types/types.h"

class qclass;
class evalformula;

inline bool is_number(const std::string& s);
inline bool is_real(const std::string& s);

class quantifiermanager;
class evalmformula;

enum class logicalconnective {lcand, lcor};

struct logicalsentence {
    int item {};
    std::vector<logicalsentence> ls {};
    logicalconnective lc {logicalconnective::lcand};
    bool negated {false};
};

inline std::vector<VERTEX_t> range_to_n(VERTEX_t n) {
    std::vector<VERTEX_t> v(n);
    std::iota(v.begin(), v.end(), 0);
    return v;
}


bool evalsentence( logicalsentence ls, std::vector<bool> literals );

logicalsentence lscombine( const logicalsentence ls1, const logicalsentence ls2, const logicalconnective lc );



inline const std::map<std::string,formulaoperator> operatorsmap
    {{"^",formulaoperator::foexponent},
        {"*",formulaoperator::fotimes},
        {"/",formulaoperator::fodivide},
        {"+",formulaoperator::foplus},
        {"-",formulaoperator::fominus},
        {"%",formulaoperator::fomodulus},
        {"AND",formulaoperator::foand},
        {"OR",formulaoperator::foor},
        {"NOT",formulaoperator::fonot},
        {"&&",formulaoperator::foand},
        {"||",formulaoperator::foor},
        {"XOR",formulaoperator::foxor},
        {"!",formulaoperator::fonot},
        {"IMPLIES",formulaoperator::foimplies},
        {"IFF",formulaoperator::foiff},
        {"IF",formulaoperator::foif},
        {"==",formulaoperator::foe},
        {"<=",formulaoperator::folte},
        {"<",formulaoperator::folt},
        {">=",formulaoperator::fogte},
        {">",formulaoperator::fogt},
        {"!=",formulaoperator::fone},
        {"SET",formulaoperator::foqset},
        {"SETD",formulaoperator::foqdupeset},
        {"TUPLE", formulaoperator::foqtuple},
        {"FORALL",formulaoperator::foqforall},
        {"EXISTS",formulaoperator::foqexists},
        {"ANY", formulaoperator::foqany},
        {"EXISTSUNIQUE", formulaoperator::foqexistsunique},
        {"ANYN",formulaoperator::foqanyn},
        {"EXISTSNUNIQUE", formulaoperator::foqexistsnunique},
        {"EXISTSN", formulaoperator::foqexistsn},
        {"FORALLN", formulaoperator::foqforalln},
        {"CUP",formulaoperator::founion},
        {"CUPD",formulaoperator::fodupeunion},
        {"CAP",formulaoperator::fointersection},
        {"ELT",formulaoperator::foelt},
        {"SUM",formulaoperator::foqsum},
        {"MIN",formulaoperator::foqmin},
        {"MAX",formulaoperator::foqmax},
        {"PRODUCT",formulaoperator::foqproduct},
        {"AVERAGE",formulaoperator::foqaverage},
        {"RANGE",formulaoperator::foqrange},
        {"TALLY",formulaoperator::foqtally},
        {"COUNT",formulaoperator::foqcount},
        {"BIGCUP",formulaoperator::foqunion},
        {"BIGCUPD",formulaoperator::foqdupeunion},
        {"BIGCAP", formulaoperator::foqintersection},
        {"MEDIAN", formulaoperator::foqmedian},
        {"MODE", formulaoperator::foqmode},
        {"?", formulaoperator::foswitch},
        {":", formulaoperator::focases},
        {"IN", formulaoperator::foin},
        {"NAMING", formulaoperator::fonaming},
        {"AS", formulaoperator::foas},
        {"SETMINUS", formulaoperator::fosetminus},
        {"SETXOR", formulaoperator::fosetxor},
        {"MEET", formulaoperator::fomeet},
        {"DISJOINT", formulaoperator::fodisjoint},
        {"THREADED", formulaoperator::fothreaded},
        {"GPU", formulaoperator::fogpu},
        {"PARTITION", formulaoperator::forpartition},
        {"SORT", formulaoperator::forsort}};

inline std::map<formulaoperator,bool> booleanopslookup {
                            {formulaoperator::foqexists,false},
                            {formulaoperator::foqforall,false},
                            {formulaoperator::foqsum,false},
                            {formulaoperator::foqproduct,false},
                            {formulaoperator::foqmin,false},
                            {formulaoperator::foqmax,false},
                            {formulaoperator::foqrange,false},
                            {formulaoperator::foqaverage,false},
                            {formulaoperator::foqtally,false},
                            {formulaoperator::foqcount,false},
                            {formulaoperator::foqset,false},
                            {formulaoperator::foqdupeset,false},
                            {formulaoperator::foqtuple,false},
                            {formulaoperator::foqunion,false},
                            {formulaoperator::foqdupeunion,false},
                            {formulaoperator::foqintersection,false},
                            {formulaoperator::foqmedian,false},
                            {formulaoperator::foqmode,false},
                            {formulaoperator::foqany,false},
                            {formulaoperator::foqexistsunique,false},
                            {formulaoperator::foqanyn,false},
                            {formulaoperator::foqexistsnunique,false},
                            {formulaoperator::foqexistsn,false},
                            {formulaoperator::foqforalln,false},
                            {formulaoperator::fonaming,false},
                            {formulaoperator::foexponent,false},
                            {formulaoperator::fotimes,false},
                            {formulaoperator::fodivide,false},
                            {formulaoperator::fomodulus,false},
                            {formulaoperator::foplus,false},
                            {formulaoperator::fominus,false},
                            {formulaoperator::foe,false},
                            {formulaoperator::folte,false},
                            {formulaoperator::folt,false},
                            {formulaoperator::fogte,false},
                            {formulaoperator::fogt,false},
                            {formulaoperator::fone,false},
                            {formulaoperator::foelt,false},
                            {formulaoperator::fonot,false},
                            {formulaoperator::foand,true},
                            {formulaoperator::foor,true},
                            {formulaoperator::foxor,true},
                            {formulaoperator::foimplies,true},
                            {formulaoperator::foiff,true},
                            {formulaoperator::foif,true},
                            {formulaoperator::founion,false},
                            {formulaoperator::fodupeunion,false},
                            {formulaoperator::fointersection,false},
                            {formulaoperator::foswitch,false},
                            {formulaoperator::focases, false},
                            {formulaoperator::foin, false},
                            {formulaoperator::foas, false},
                            {formulaoperator::fosetminus, false},
                            {formulaoperator::fosetxor, false},
                            {formulaoperator::fomeet, false},
                            {formulaoperator::fodisjoint, false},
                            {formulaoperator::fothreaded, false},
                               {formulaoperator::fogpu, false},
                            {formulaoperator::forsort, false},
                            {formulaoperator::forpartition, false}
};



inline std::map<formulaoperator,bool> equalityopslookup {
                            {formulaoperator::foqexists,false},
                            {formulaoperator::foqforall,false},
                            {formulaoperator::foqsum,false},
                            {formulaoperator::foqproduct,false},
                            {formulaoperator::foqmin,false},
                            {formulaoperator::foqmax,false},
                            {formulaoperator::foqrange,false},
                            {formulaoperator::foqaverage,false},
                            {formulaoperator::foqtally,false},
                            {formulaoperator::foqcount,false},
                            {formulaoperator::foqset,false},
                            {formulaoperator::foqdupeset,false},
                            {formulaoperator::foqtuple,false},
                            {formulaoperator::foqunion,false},
                            {formulaoperator::foqdupeunion,false},
                            {formulaoperator::foqintersection,false},
                            {formulaoperator::foqmedian,false},
                            {formulaoperator::foqmode,false},
                            {formulaoperator::foqany,false},
                            {formulaoperator::foqexistsunique,false},
                            {formulaoperator::foqanyn,false},
                            {formulaoperator::foqexistsnunique,false},
                            {formulaoperator::foqexistsn,false},
                            {formulaoperator::foqforalln,false},
                            {formulaoperator::fonaming,false},
                            {formulaoperator::foexponent,false},
                            {formulaoperator::fotimes,false},
                            {formulaoperator::fodivide,false},
                            {formulaoperator::fomodulus,false},
                            {formulaoperator::foplus,false},
                            {formulaoperator::fominus,false},
                            {formulaoperator::foe,true},
                            {formulaoperator::folte,true},
                            {formulaoperator::folt,true},
                            {formulaoperator::fogte,true},
                            {formulaoperator::fogt,true},
                            {formulaoperator::fone,true},
                            {formulaoperator::foelt,false},
                            {formulaoperator::fonot,false},
                            {formulaoperator::foand,false},
                            {formulaoperator::foor,false},
                            {formulaoperator::foxor,false},
                            {formulaoperator::foimplies,false},
                            {formulaoperator::foiff,false},
                            {formulaoperator::foif,false},
                            {formulaoperator::founion,false},
                            {formulaoperator::fodupeunion,false},
                            {formulaoperator::fointersection,false},
                            {formulaoperator::foswitch,false},
                            {formulaoperator::focases, false},
                            {formulaoperator::foin, false},
                            {formulaoperator::foas, false},
                            {formulaoperator::fosetminus, false},
                            {formulaoperator::fosetxor, false},
                            {formulaoperator::fomeet, true},
                            {formulaoperator::fodisjoint, true},
                            {formulaoperator::fothreaded, false},
                            {formulaoperator::fogpu, false},
                            {formulaoperator::forsort, false},
                            {formulaoperator::forpartition, false}
};



inline std::map<formulaoperator,bool> quantifieropslookup {
                            {formulaoperator::foqexists,true},
                            {formulaoperator::foqforall,true},
                            {formulaoperator::foqsum,true},
                            {formulaoperator::foqproduct,true},
                            {formulaoperator::foqmin,true},
                            {formulaoperator::foqmax,true},
                            {formulaoperator::foqrange,true},
                            {formulaoperator::foqaverage,true},
                            {formulaoperator::foqtally,true},
                            {formulaoperator::foqcount,true},
                            {formulaoperator::foqset,true},
                            {formulaoperator::foqdupeset,true},
                            {formulaoperator::foqtuple,true},
                            {formulaoperator::foqunion,true},
                            {formulaoperator::foqdupeunion,true},
                            {formulaoperator::foqintersection,true},
                            {formulaoperator::foqmedian,true},
                            {formulaoperator::foqmode,true},
                            {formulaoperator::foqany,true},
                            {formulaoperator::foqexistsunique,true},
                            {formulaoperator::foqanyn,true},
                            {formulaoperator::foqexistsnunique,true},
                            {formulaoperator::foqexistsn,true},
                            {formulaoperator::foqforalln,false},
                            {formulaoperator::fonaming,true},
                            {formulaoperator::foexponent,false},
                            {formulaoperator::fotimes,false},
                            {formulaoperator::fodivide,false},
                            {formulaoperator::fomodulus,false},
                            {formulaoperator::foplus,false},
                            {formulaoperator::fominus,false},
                            {formulaoperator::foe,false},
                            {formulaoperator::folte,false},
                            {formulaoperator::folt,false},
                            {formulaoperator::fogte,false},
                            {formulaoperator::fogt,false},
                            {formulaoperator::fone,false},
                            {formulaoperator::foelt,false},
                            {formulaoperator::fonot,false},
                            {formulaoperator::foand,false},
                            {formulaoperator::foor,false},
                            {formulaoperator::foxor,false},
                            {formulaoperator::foimplies,false},
                            {formulaoperator::foiff,false},
                            {formulaoperator::foif,false},
                            {formulaoperator::founion,false},
                            {formulaoperator::fodupeunion,false},
                            {formulaoperator::fointersection,false},
                            {formulaoperator::foswitch,false},
                            {formulaoperator::focases, false},
                            {formulaoperator::foin, false},
                            {formulaoperator::foas, false},
                            {formulaoperator::fosetminus, false},
                            {formulaoperator::fosetxor, false},
                            {formulaoperator::fomeet, false},
                            {formulaoperator::fodisjoint, false},
                            {formulaoperator::fothreaded, false},
                            {formulaoperator::fogpu, false},
                            {formulaoperator::forsort, false},
                            {formulaoperator::forpartition, false}
};

std::vector<std::string> parsecomponents( std::string str);

logicalsentence parsesentenceinternal (std::vector<std::string> components, int nesting );

logicalsentence parsesentence( std::string sentence );

class formulaclass;

struct fnstruct {
    double (*fn)(std::vector<double>&);
    std::vector<formulaclass*> ps;
    std::string nm {};
};

struct litstruct
{
    int l;
    std::string lname;
    std::vector<formulaclass*> ps;
};

struct variablestruct
{
    int l;
    std::string name;
    std::vector<formulaclass*> ps {};
};

struct setstruct
{
    std::vector<formulaclass*> elts;
};




/////////////////////////////////////////////////////////////////////////////////////////////////////////


class qclass {
public:
    std::string name;
    valms qs;
    formulaclass* superset {};
    formulaclass* alias {};
    formulaclass* cntforquota {}; // for foqanyn foqexistsnunique etc
    formulaclass* value {};
    int CUDAfastidx = -1;
    bool secondorder = false;
    void eval( const std::vector<std::string>& q, int& pos)
    {
        name = q[pos];
        ++pos;
        if (q[pos] == "SUBSETEQ") {
            qs.t = mtset;
            secondorder = true;
        } else
            // if (q[pos] == "SUBSETEQP") {
                // qs.t = mtpairset;
                    // } else
                        if (q[pos] == "IN") {
                            // qs.t = mtdiscrete;
                            secondorder = false;
                        }
        // else
        // if (q[pos] == "INP") {
        // qs.t = mtpair;
        // }
                        else {
                            std::cout << "unknown quantifier variable";
                            exit(-1);
                        }
    }
};


inline int lookup_variable( const std::string& tok, namedparams& context) {
    bool found = false;
    int i = static_cast<int>(context.size()) - 1;
    for (; i >= 0; --i)
        found = context[i].first == tok;
    if (!found)
        return -1;
    return i+1;
}

struct formulavalue {
    valms v;
    litstruct lit;
    fnstruct fns;
    std::vector<qclass*> qcs;
    formulaclass* criterion;
    formulaclass* cntforquota {}; // for foqanyn etc
    variablestruct vs;
    setstruct ss;
    bool subgraph;
};

class formulaclass {
protected:
    mutable std::deque<valms> eval_pool {};
public:
    valms& alloc_valms(measuretype type, bool owns_ptrs = true) const {
        valms& slot = eval_pool.emplace_back();
        slot.t = type;
        slot.owns_ptrs = owns_ptrs;
        return slot;
    }

    void clear_pool() const {
        eval_pool.clear();
    }

    std::vector<qclass*> boundvariables {};
    formulaclass* criterion {};
    formulaclass* cntforquota {}; // for foqanyn and foqexistsnunique
    formulavalue v;
    formulaclass* fcleft;
    formulaclass* fcright;
    formulaoperator fo;
    bool threaded = false;
    bool gpu = false;
    formulaclass(formulavalue vin, formulaclass* fcleftin, formulaclass* fcrightin, formulaoperator foin)
        : v{vin}, fcleft(fcleftin), fcright(fcrightin), fo(foin), cntforquota{vin.cntforquota} {}
    ~formulaclass() {
        //delete fcleft;
        //delete fcright;
        //if (fo == formulaoperator::fofunction) {
        //    for (auto fnf : v.fns.ps)
        //        delete fnf;
        //}
        // if (fo == formulaoperator::fovariable) {
            //if (v.v.t == mtset || v.v.t == mtpairset)
            //    delete v.v.seti;
        // }
    }

};



formulaclass* fccombine( const formulavalue& item, formulaclass* fc1, formulaclass* fc2, formulaoperator fo );


inline std::map<formulaoperator,int> precedencemap {
                            {formulaoperator::foqexists,0},
                            {formulaoperator::foqforall,0},
                            {formulaoperator::foqsum,0},
                            {formulaoperator::foqproduct,0},
                            {formulaoperator::foqmin,0},
                            {formulaoperator::foqmax,0},
                            {formulaoperator::foqrange,0},
                            {formulaoperator::foqaverage,0},
                            {formulaoperator::foqtally,0},
                            {formulaoperator::foqcount,0},
                            {formulaoperator::foqset,0},
                            {formulaoperator::foqdupeset,0},
                            {formulaoperator::foqtuple,0},
                            {formulaoperator::foqunion,0},
                            {formulaoperator::foqdupeunion,0},
                            {formulaoperator::foqintersection,0},
                            {formulaoperator::foqmedian,0},
                            {formulaoperator::foqmode,0},
                            {formulaoperator::foqany,0},
                            {formulaoperator::foqexistsunique,0},
                            {formulaoperator::foqanyn,0},
                            {formulaoperator::foqexistsnunique,0},
                            {formulaoperator::foqexistsn,0},
                            {formulaoperator::foqforalln,0},
                            {formulaoperator::fonaming,0},
                            {formulaoperator::foexponent,1},
                            {formulaoperator::fotimes,2},
                            {formulaoperator::fodivide,2},
                            {formulaoperator::fomodulus,2},
                            {formulaoperator::foplus,3},
                            {formulaoperator::fominus,3},
                            {formulaoperator::foe,4},
                            {formulaoperator::folte,4},
                            {formulaoperator::folt,4},
                            {formulaoperator::fogte,4},
                            {formulaoperator::fogt,4},
                            {formulaoperator::fone,4},
                            {formulaoperator::foelt,4},
                            {formulaoperator::fonot,5},
                            {formulaoperator::foand,6},
                            {formulaoperator::foor,6},
                            {formulaoperator::foxor,6},
                            {formulaoperator::foimplies,6},
                            {formulaoperator::foiff,6},
                            {formulaoperator::foif,6},
                            {formulaoperator::founion,3},
                            {formulaoperator::fodupeunion,3},
                            {formulaoperator::fointersection,3},
                            {formulaoperator::foswitch,8},
                            {formulaoperator::focases, 7},
                            {formulaoperator::foin, 8},
                            {formulaoperator::foas, 8},
                            {formulaoperator::fosetminus, 3},
                            {formulaoperator::fosetxor, 3},
                            {formulaoperator::fomeet, 3},
                            {formulaoperator::fodisjoint, 3}};


bool is_operator( const std::string& tok );




formulaclass* parseformula(
    const std::string& sentence,
    const std::vector<int>& litnumps,
    const std::vector<measuretype>& littypes,
    const std::vector<std::string>& litnames,
    namedparams& ps,
    const std::map<std::string,std::pair<double (*)(std::vector<double>&),uint8_t>>* fnptrs = &global_fnptrs  );

class evalformula
{
protected:
    void preprocessbindvariablenames( formulaclass* fc, namedparams& context );
    std::vector<std::shared_ptr<setitr>> tocleanup {};

public:
    THREADINDEX_t thread_count = std::thread::hardware_concurrency();
    THREADINDEX_t threadcountforeval = 1;
    graphtype* g {};
    std::vector<std::vector<const valms*>> literals {{}};
    std::map<std::string,std::pair<double (*)(std::vector<double>&),uint8_t>>*fnptrs = &global_fnptrs;

    virtual const valms* evalbin( const std::vector<const valms*>& ps, THREADINDEX_t threadnumber ) {VALMS_t v; return v;}
    virtual const valms* evalpslit( const int l, namedparams& context, neighborstype* subgraph, params& ps, THREADINDEX_t threadnumber);
    virtual const valms* evalvariable( variablestruct& v, namedparams& context, const std::vector<VERTEX_t>& vidxin );
    virtual const valms* evalvariablederef( variablestruct& v, namedparams& context, const std::vector<VERTEX_t>& vidxin );
    virtual const valms* eval( formulaclass& fc, namedparams& context, const THREADINDEX_t threadnumber );

    evalformula() {}
    virtual ~evalformula()
    {
        // cleanup(out.t == mtset || out.t == mttuple ? out.seti : nullptr);
    }

};

// outdated by map in math.cu
// inline bool quantifierops( const formulaoperator fo );


inline bool searchfcforvariable( formulaclass* fc, std::vector<std::string> bound = {});


void idealizeset( std::vector<const valms*>& tot, valms& res);

void idealizetuple( std::vector<valms>& tot, valms& res);




class quantifiermanager
{
public:
    evalmformula* emf;
    formulaclass& fc;

    // If prepwork() is ever called more than once on the same quantifiermanager instance,
    // clear supersetpos.clear(); before owned_supersets.clear(); so no itrpos
    // outlives its setitr parent during re-initialization.

    std::vector<SETITR_ptr> owned_supersets {};
    std::vector<itrpos> supersetpos {};
    VERTEX_t k = 0;
    namedparams& context;
    std::vector<VERTEX_t> i {};
    // std::vector<valms> vv {};
    size_t originalcontextsize;
    formulaclass* criterion;
    formulaclass* cntforquota; // for foqanyn and foqexistsnunique
    unsigned computedcntforquota;
    bool vacuouslytrue = false;
    std::vector<bool> needtodeletevseti {};
    std::vector<std::pair<VERTEX_t,VERTEX_t>> a;
    size_t contextidxA = INT_MAX;
    size_t contextidxB = INT_MAX;
    THREADINDEX_t threadnumber = 0;
    bool extractedfromaset = false; // e.g. SETD (u IN V, phi(u), u) <-- where the components are just the set elements
    uint64_t* extractedbitmask = nullptr;

    void prepwork();

    bool ended();

    void singleadvance();

    void computenamings( namedparams& context);

    void multipleadvance();

    void cleanup();

    void threadsafeadvance(WORKSPACEINDEX_t& pos, std::vector<valms*>& ress, const THREADINDEX_t tc);

    void threadsafeadvancewithcriterion(WORKSPACEINDEX_t& pos, std::vector<uint8_t>& c, std::vector<valms*>& ress, const THREADINDEX_t tc);
    quantifiermanager( evalmformula* emfin, formulaclass& fcin, namedparams& contextin, const THREADINDEX_t threadnumberin );

    virtual ~quantifiermanager();

#ifdef FLAGCALC_CUDA
    bool checkGPUquantforfast(formulaclass& fc, unsigned int& num, unsigned int& sz)
    {
        const int dimm = this->emf->ns->g->dim;
        std::vector<std::pair<std::string,valms>> c;
        c.resize(GPUQUANTFASTDIM);
        num = 0;
        int l = 0;
        while (num < GPUQUANTFASTDIM && l < fc.fcright->boundvariables.size())
        {
            if (fc.fcright->boundvariables[fc.fcright->boundvariables.size()-l-1]->superset)
            {
                valms v = emf->evalinternal(*fc.fcright->boundvariables[fc.fcright->boundvariables.size()-l-1]->superset,
                    context,threadnumber);
                c[num++] = {fc.fcright->boundvariables[fc.fcright->boundvariables.size()-l-1]->name, v};
            }
            l++;
        }

        c.resize(num);
        int i = 0;
        while (i < num && (c[i].first == "v" + std::to_string(i+1)))
            ++i;
        int j = 0;
        while (j < i && c[j].second.seti->getsize() == dimm)
            ++j;
        if (i == j && i > 0)
        {
            sz = 1;
            for (int k = 0; k < i; ++k)
                sz *= dimm;
            num = i;
            int m = 0;
            i = 0;
            while (m < fc.fcright->boundvariables.size() && i < num)
            {
                if (fc.fcright->boundvariables[fc.fcright->boundvariables.size()-m-1]->superset)
                {
                    fc.fcright->boundvariables[fc.fcright->boundvariables.size()-m-1]->CUDAfastidx = i;
                    ++i;
                }
                ++m;
            }
            return true;
        } else
            return false;
    }
#endif
};





#endif //MATH_H
