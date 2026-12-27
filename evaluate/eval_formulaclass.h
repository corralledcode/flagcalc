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
    int i = context.size() - 1;
    for ( ; i >= 0 && !found; --i)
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
public:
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
    std::vector<std::vector<valms>> literals {{}};
    std::map<std::string,std::pair<double (*)(std::vector<double>&),uint8_t>>*fnptrs = &global_fnptrs;

    virtual valms evalbin( params& ps ) {valms v; return v;}
    virtual valms evalpslit( const int l, namedparams& context, neighborstype* subgraph, params& ps );
    virtual valms evalvariable( variablestruct& v, namedparams& context, const std::vector<VERTEX_t>& vidxin );
    virtual valms evalvariablederef( variablestruct& v, namedparams& context, const std::vector<VERTEX_t>& vidxin );
    virtual valms eval( formulaclass& fc, namedparams& context, const THREADINDEX_t threadnumber );

    evalformula() {}
    virtual ~evalformula()
    {
        // cleanup(out.t == mtset || out.t == mttuple ? out.seti : nullptr);
    }

};

// outdated by map in math.cu
// inline bool quantifierops( const formulaoperator fo );


inline bool searchfcforvariable( formulaclass* fc, std::vector<std::string> bound = {});





#endif //MATH_H
