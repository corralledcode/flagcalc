//
// Created by peterglenn on 7/15/24.
//

#ifndef MATH_H
#define MATH_H

#include <map>
#include <string>
#include "mathfn.h"
#include <cmath>
#include <sstream>
#include <cstring>
#include <functional>
#include <numeric>
#include <regex>

#include "graphio.h"
// #include "config.h"
// #include "graphs.h" already included by graphio.h

#define ABSCUTOFF 0.00001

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

inline std::vector<int> range_to_n(int n) {
    std::vector<int> v(n);
    std::iota(v.begin(), v.end(), 0);
    return v;
}


bool evalsentence( logicalsentence ls, std::vector<bool> literals );

logicalsentence lscombine( const logicalsentence ls1, const logicalsentence ls2, const logicalconnective lc );


enum class formulaoperator
{foliteral,fofunction, foconstant, foderef,
    foqforall, foqexists,
    foplus, fominus, fotimes, fodivide, foexponent, fomodulus, // 11
    folte, folt, foe, fone, fogte, fogt, founion, fodupeunion, fointersection, foelt, // 21
    foand,foor,foxor,fonot,foimplies,foiff,foif,fotrue,fofalse,fovariable, fovariablederef, //32
    foqsum, foqproduct, foqmin, foqmax, foqaverage, foqrange,
    foqtally, foqcount, foqset, foqdupeset, foqtuple, foqunion, foqdupeunion, foqintersection,
    foqmedian, foqmode,
    foqany, foqexistsunique, foqanyn, foqexistsnunique, foqexistsn, foqforalln,
    foswitch, focases, foin, fonaming, foas,
    fosetminus, fosetxor, fomeet, fodisjoint,
    fothreaded, fogpu,
    forpartition, forsort};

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

struct intpair
{
    int i;
    int j;
};

struct valspair;
union vals
{
    bool bv;
    double dv;
    LONGINT iv;
    neighborstype* nsv; // which has g built in
    std::string* rv;
};

enum measuretype { mtbool, mtdiscrete, mtcontinuous, mtset, mttuple, mtstring, mtgraph, mtuncast };

inline std::map<measuretype,std::string> measuretypenames {
    {mtbool, "mtbool"},
    {mtdiscrete, "mtdiscrete"},
    {mtcontinuous, "mtcontinuous"},
    {mtset, "mtset"},
    {mttuple, "mttuple"},
    {mtstring, "mtstring"},
    {mtgraph, "mtgraph"},
    {mtuncast, "mtuncast"}};


class setitr;
class itrpos;

bool setsubseteq( itrpos* in1, itrpos* in2);
bool tupleeq( itrpos* in1, itrpos* in2);

struct valms
{
    measuretype t = mtbool;
    union {
        vals v;
        setitr* seti;
        valms* uv;
    };
//    valms() : valms(mtbool,{},nullptr) {};
//    valms( measuretype tin, vals vin, setitr* setiin );
};

void mtconvertboolto( const bool vin, valms& vout );
void mtconvertdiscreteto( const int vin, valms& vout );
void mtconvertcontinuousto( const double vin, valms& vout );
void mtconvertsetto( setitr* vin, valms& vout );
void mtconverttupleto( setitr* vin, valms& vout );
void mtconvertstringto( std::string* vin, valms& vout );
void mtconvertgraphto( neighborstype* vin, valms& vout );
void mtconverttobool( const valms& vin, bool& vout );
void mtconverttodiscrete( const valms& vin, LONGINT& vout );
void mtconverttocontinuous( const valms& vin, double& vout );
void mtconverttoset( const valms& vin, setitr*& vout );
void mtconverttotuple( const valms& vin, setitr*& vout );
void mtconverttostring( const valms& vin, std::string*& vout );
void mtconverttograph( const valms& vin, neighborstype*& vout );

void mtconverttype1( const valms& vin, valms& vout );
void mtconverttype2( const valms& vin, valms& vout );

bool mtareequal( const valms& v1, const valms& v2 );
bool mtareequalgenerous( const valms& v, const valms& w );
bool graphsequal( graphtype* g1, graphtype* g2 );

using params = std::vector<valms>;

using namedparams = std::vector<std::pair<std::string,valms>>;

class setitr {
public:
    int usecount = 0;
    bool generative = false;
    std::vector<valms> totality {};

    itrpos* getitrpos(const bool track = true);
    std::vector<itrpos*> todelete {};


    LONGINT pos = -1;
    virtual LONGINT getsize() {return 0;}
    measuretype t = mtdiscrete;

    virtual void reset() {pos = -1;}
    virtual bool ended() {return pos+1 >= getsize();}
    virtual valms getnext()
    {
        ++pos;
        valms v;
        v.t = mtbool;
        v.v.bv = false;
        return v;
    }
    virtual bool iselt( valms v ) {
        reset();
        while (!ended()) {
            valms u = getnext();
            if (mtareequal(v,u))
                return true;
        }
        return false;
    }
    virtual void cleanup();
    virtual bool safetodelete() {
        auto res = usecount <= 0;
/*
        for (int i = 0; res && i < totality.size(); ++i) {
            auto s = totality[i];
            if (s.t == mtset || s.t == mttuple)
                res = res && s.seti->safetodelete();
        }*/
        return res;
    }
    setitr() {}

    virtual ~setitr();

    virtual std::unique_ptr<setitr> clone()
    {   // may want to add getitrpos here and make sure totality is computed
        auto res = std::make_unique<setitr>();
        res->totality = totality;
        return res;
    }
};



class itrpos
{
public:
    setitr* parent;
    LONGINT pos = -1;
    bool ended()
    {
        // std::cout << "itrpos.ended " << pos+1 << ", " << parent->getsize() << "\n";
        // if (parent->usecount <= 0)
            // std::cout << "hark\n";
        return (pos+1 >= parent->getsize());
    }
    void reset() {pos = -1;}
    LONGINT getsize() {return parent->getsize();}
    virtual valms getnext()
    {
        if (ended())
            std::cout << "itrpos.getnext() called with ended == true\n";
        ++pos;
        while (pos >= parent->totality.size() && !parent->ended())
        {
            // if (parent->pos+1 > parent->totality.size())
            // {
                // std::cout << "parent pos of " << parent->pos << " exceeds parent totality size of " << parent->totality.size() << "\n";
                // parent->reset();
            // }
            while (parent->pos+1 < parent->totality.size())
            {
                std::cout << "pos " << pos << ", parent->pos == " << parent->pos << ", parent->totality.size() == " << parent->totality.size() << std::endl;
                if (parent->ended())
                    break;
                std::cout << "itrpos::getnext calling parent->getnext...\n";
                parent->getnext();
                std::cout << "...complete\n";

            }
            if (!parent->ended())
            {
                // std::cout << "[2] itrpos::getnext calling parent->getnext...\n";
                parent->getnext();
                // std::cout << "[2] ...complete\n";
            }
        }
        if (pos < parent->totality.size())
        {
            //std::cout << "pos == " << pos << std::endl;
            // std::cout << "parent totality pos t == " << parent->totality[pos].t << std::endl;
            // std::cout << "iv " << parent->totality[pos].v.iv << std::endl;

            return parent->totality[pos];
        } else {
            std::cerr << "pos == " << pos << " exceeds parent totality size of " << parent->totality.size() << ", ended() == " << this->ended() << "\n";
            exit(1);
        }
    }
    itrpos(setitr* parentin) : parent{parentin} {
        // parent->usecount++;
    }
    ~itrpos() {
        // parent->usecount--;
    }
};

inline itrpos* setitr::getitrpos(const bool track)
{
    auto itr = new itrpos(this);
    // if (track)
        // todelete.push_back(itr); // not thread safe, so commented out
    return itr;
}

inline void setitr::cleanup() {
    for (auto t : totality)
        if (t.t == mtset || t.t == mttuple) {
            if (t.seti->usecount <= 0) {
                if (t.seti->generative)
                    t.seti->cleanup();
                delete t.seti;
            }
        }
    totality.clear();
}


inline setitr::~setitr() {
    // cleanup();
    for (auto t : todelete)
        delete t;
    todelete.clear();
}

inline void claimset( const valms& v ) {
    if (v.t == mtset || v.t == mttuple) {
        v.seti->usecount++;
        for (auto t : v.seti->totality)
            claimset(t);
    }
}
inline void claimsetitr( setitr*& s ) {
    s->usecount++;
    for (auto t : s->totality)
        claimset(t);
}

inline bool operator==(const valms& a1, const valms& a2)
{
    switch (a1.t) {
    case measuretype::mtcontinuous:
            switch (a2.t) {
                case measuretype::mtcontinuous: return a1.v.dv == a2.v.dv;
                case measuretype::mtdiscrete: return a1.v.dv == (double)a2.v.iv;
                case measuretype::mtbool: return a1.v.dv == (double)a2.v.bv;
                default: return false;
            }
    case measuretype::mtdiscrete:
            switch (a2.t) {
                case measuretype::mtcontinuous: return a1.v.iv == (int)a2.v.dv;
                case measuretype::mtdiscrete: return a1.v.iv == a2.v.iv;
                case measuretype::mtbool: return a1.v.iv == (int)a2.v.bv;
                default: return false;
            }
    case measuretype::mtbool:
            switch (a2.t) {
                case measuretype::mtcontinuous: return a1.v.bv == (bool)a2.v.dv;
                case measuretype::mtdiscrete: return a1.v.bv == (bool)a2.v.iv;
                case measuretype::mtbool: return a1.v.bv == a2.v.bv;
                default: return false;
                    }
    case measuretype::mtset:
        { // code below assumes both sets sorted
            std::cout << "early code being used...\n"; // as coded, probably not capable of nested sets...
            auto i1 = a1.seti->getitrpos(false);
            auto i2 = a2.seti->getitrpos(false);
            bool match = i1->getsize() == i2->getsize();
            while (match && !i1->ended())
            {
                valms v = i1->getnext();
                match = match && !i2->ended() && v == i2->getnext();
            }
            delete i1;
            delete i2;
            return match;
        }
    }
}

/*
inline bool operator<(const valms& a1, const valms& a2)
{
    // if (a1.t < a2.t)
        // return true;
    if (a1.t == a2.t)
        switch (a1.t) {
    case measuretype::mtcontinuous:
        return a1.v.dv < a2.v.dv;
    case measuretype::mtdiscrete:
        return a1.v.iv < a2.v.iv;
    case measuretype::mtbool:
        return a1.v.bv < a2.v.bv;
    case measuretype::mtset: {}
        }
    return false;
}


inline bool operator>(const valms& a1, const valms& a2)
{
    return a2 < a1;
}


inline bool operator<=(const valms& a1, const valms& a2)
{
    // if (a1.t < a2.t)
        // return true;
    if (a1 == a2)
        return true;
    if (a1.t == a2.t)
        switch (a1.t) {
    case measuretype::mtcontinuous:
        return a1.v.dv < a2.v.dv;
    case measuretype::mtdiscrete:
        return a1.v.iv < a2.v.iv;
    case measuretype::mtbool:
        return a1.v.bv < a2.v.bv;
    case measuretype::mtset: {}
            // to do...
        }
    return false;
}
inline bool operator>=(const valms& a1, const valms& a2)
{
    return a2 <= a1;
}
*/

class setitrmodeone : public setitr
{
    public:

    bool computed = false;
    std::vector<std::unique_ptr<setitr>> duplicatedSmartPtr {};
    virtual void compute() {computed = true;}
    LONGINT getsize() override
    {
        if (!computed)
        {
            compute();
            computed = true;
        }
        return totality.size();
    }
    bool ended() override
    {
        return pos+1 >= getsize();
    }
    valms getnext() override
    {
        if (!computed)
        {
            compute();
            computed = true;
            pos = -1;
        }
        if (!ended())
        {
            ++pos;
            return totality[pos];
        } else
        {
            std::cout << "setitrmodeone getnext() called with ended() == true\n";
            valms v;
            v.t = mtdiscrete;
            v.v.iv = 0;
            return v;
        }
    }

    setitrmodeone() {}

    setitrmodeone( const std::vector<valms>& totalityin )
    {
        totality = totalityin;
        // t = mtset;
        pos = -1;
        computed = true;
    }

    std::unique_ptr<setitr> clone() override {
        compute();
        std::vector<valms> tot {};
        for (auto s : totality)
        {
            valms v {s};
            if (s.t == mtset || s.t == mttuple)
            {
                duplicatedSmartPtr.push_back(s.seti->clone());
                v.seti = duplicatedSmartPtr.back().get();
            }
            tot.push_back(v);
        }

        auto res = std::make_unique<setitrmodeone>(tot);
        return res;
    }

};


class setitrtupleappend : public setitrmodeone {
public:
    setitr* setA;
    setitr* setB;
    public:
    void compute() override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        std::vector<valms> temp {};
        // totality.clear();
        while (!Aitr->ended())
        {
            temp.push_back(Aitr->getnext());
            // claimset(temp.back());
            // totality.push_back(Aitr->getnext());
        }
        while (!Bitr->ended())
        {
            temp.push_back(Bitr->getnext());
            // claimset(temp.back());
        }
        totality.resize(temp.size());
        for (int i = 0; i < temp.size(); i++)
            totality[i] = temp[i];
        computed = true;
        reset();
        delete Aitr;
        delete Bitr;
    }
    setitrtupleappend(setitr* a, setitr* b) : setA{a}, setB{b}
    {
        reset();
        compute();
    }
};

class setitrunion : public setitrmodeone
{
    setitr* setA;
    setitr* setB;
    public:
    void compute() override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        std::vector<valms> temp {};
        // totality.clear();
        while (!Aitr->ended())
        {
            temp.push_back(Aitr->getnext());
            // totality.push_back(Aitr->getnext());
            // claimset(temp.back());
        }
        while (!Bitr->ended())
        {
            bool found = false;
            valms v = Bitr->getnext();

            for (int i = 0; !found && i < temp.size(); i++)
                found = mtareequalgenerous(temp[i], v);
            if (!found) {
                // claimset(v);
                temp.push_back(v);
            }
        }
        totality.resize(temp.size());
        for (int i = 0; i < temp.size(); i++)
            totality[i] = temp[i];
        computed = true;
        reset();
        delete Aitr;
        delete Bitr;
    }

    setitrunion(setitr* a, setitr* b) : setA{a}, setB{b}
    {
        reset();
        compute();
    };

};

class setitrpluralunion : public setitrmodeone
{
    std::vector<setitr*> sets;
public:
    void compute() override
    {
        std::vector<valms> temp {};
        for (auto s : sets)
        {
            auto itr = s->getitrpos(false);
            while (!itr->ended())
            {
                bool found = false;
                valms v = itr->getnext();
                for (int i = 0; !found && i < temp.size(); i++)
                    found = mtareequalgenerous(temp[i], v);
                if (!found) {
                    // claimset(v);
                    temp.push_back(v);
                }
            }
            delete itr;
        }
        totality.resize(temp.size());
        for (int i = 0; i < temp.size(); i++)
            totality[i] = temp[i];
        computed = true;
        reset();
    }

    setitrpluralunion(std::vector<setitr*> setsin) : sets{setsin}
    {
        reset();
        compute();
    };

};



class setitrdupeunion : public setitrmodeone
{
    public:
    setitr* setA;
    setitr* setB;

    void compute() override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        std::vector<valms> temp {};
        // totality.clear();
        while (!Aitr->ended())
        {
            temp.push_back(Aitr->getnext());
            // totality.push_back(Aitr->getnext());
        }
        while (!Bitr->ended())
        {
            temp.push_back(Bitr->getnext());
        }

        totality.resize(temp.size());
        for (int i = 0; i < temp.size(); i++)
            totality[i] = temp[i];
        computed = true;
        reset();
        delete Aitr;
        delete Bitr;
    }

    setitrdupeunion(setitr* a, setitr* b) : setA{a}, setB{b}
    {
        reset();
        compute();
    };

};

class setitrpluraldupeunion : public setitrmodeone
{
protected:
    std::vector<setitr*> sets;
public:
    void compute() override
    {
        std::vector<valms> temp {};
        for (auto s : sets)
        {
            auto itr = s->getitrpos(false);
            while (!itr->ended())
            {
                valms v = itr->getnext();
                temp.push_back(v);
            }
            delete itr;
        }
        totality.resize(temp.size());
        for (int i = 0; i < temp.size(); i++)
            totality[i] = temp[i];
        computed = true;
        reset();
    }

    setitrpluraldupeunion(std::vector<setitr*> setsin) : sets{setsin}
    {
        // reset();
        compute();
    };
    std::unique_ptr<setitr> clone() override {
        std::vector<setitr*> newsets {};
        for (auto s : sets)
        {
            duplicatedSmartPtr.push_back(s->clone());
            auto t = duplicatedSmartPtr.back().get();
            newsets.push_back(t);
        }
        auto res = std::make_unique<setitrpluraldupeunion>(newsets);
        return res;
    }


};



class setitrintersection : public setitrmodeone
{
public:
    setitr* setA {};
    setitr* setB {};
    void compute() override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        std::vector<valms> temp {};
        std::vector<valms> temp2 {};
        // totality.clear();
        while (!Aitr->ended())
        {
            temp.push_back(Aitr->getnext());
        }
        while (!Bitr->ended())
        {
            bool found = false;
            valms v = Bitr->getnext();
            for (int i = 0; !found && i < temp.size(); i++)
                found = found || mtareequalgenerous(temp[i], v);
            /*
                if (v.t == temp[i].t)
                    if (v.t == mtbool || v.t == mtdiscrete || v.t == mtcontinuous)
                        found = found || v == temp[i];
                    else
                        if (v.t == mtset)
                        {
                            auto tmpitr1 = v.seti->getitrpos(false);
                            auto tmpitr2 = temp[i].seti->getitrpos(false);
                            found = found || (setsubseteq( tmpitr1, tmpitr2) && setsubseteq( tmpitr2, tmpitr1 ));
                            delete tmpitr1;
                            delete tmpitr2;
                        } else
                            if (v.t == mttuple)
                            {
                                auto tmpitr1 = v.seti->getitrpos(false);
                                auto tmpitr2 = temp[i].seti->getitrpos(false);
                                found = found || tupleeq( tmpitr1, tmpitr2);
                                delete tmpitr1;
                                delete tmpitr2;

                            }
                            else
                                std::cout << "Unsupported type " << v.t << " in setitrintersection\n";
                */
            if (found)
                temp2.push_back(v);
        }
        totality.resize(temp2.size());
        for (int i = 0; i < temp2.size(); i++)
            totality[i] = temp2[i];
        computed = true;
        reset();
        delete Aitr;
        delete Bitr;
    }

    setitrintersection(setitr* a, setitr* b) : setA{a}, setB{b}
    {
        reset();
        compute();
    };

};

class setitrpluralintersection : public setitrmodeone
{
public:
    std::vector<setitr*> sets {};
    void compute() override
    {
        totality.clear();
        std::vector<valms> temp {};
        if (sets.size() == 0)
            return;
        auto itr = sets[0]->getitrpos(false);
        while (!itr->ended())
            temp.push_back(itr->getnext());
        delete itr;
        std::vector<valms> temp2 = temp;
        for (int i = 1; i < sets.size(); i++)
        {
            temp2.clear();
            auto itr2 = sets[i]->getitrpos(false);
            while (!itr2->ended())
            {
                bool found = false;
                valms v = itr2->getnext();
                for (int i = 0; !found && i < temp.size(); i++)
                    found = found || mtareequalgenerous(temp[i], v);
                if (found)
                    temp2.push_back(v);
            }
            delete itr2;
            temp = temp2;
        }
        totality.resize(temp2.size());
        for (int i = 0; i < temp2.size(); i++)
            totality[i] = temp2[i];
        computed = true;
        reset();
    }

    setitrpluralintersection(std::vector<setitr*> setsin) : sets{setsin}
    {
        reset();
        compute();
    };

};



class setitrsetminus : public setitrmodeone
{
    public:
    setitr* setA;
    setitr* setB;
    void compute() override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        totality.clear();
        std::vector<valms> temp {};
        while (!Aitr->ended())
        {
            bool found = false;
            valms v = Aitr->getnext();
            Bitr->reset();
            while (!found && !Bitr->ended()) {
                valms omitv = Bitr->getnext();
                found = found || mtareequal(v,omitv);
            }
            if (!found)
                temp.push_back(v);
        }
        totality.resize(temp.size());
        for (int i = 0; i < temp.size(); i++)
            totality[i] = temp[i];
        computed = true;
        reset();
        delete Aitr;
        delete Bitr;
    }

    setitrsetminus(setitr* a, setitr* b) : setA{a}, setB{b}
    {
        reset();
        compute();
    };

};


class setitrsetxor : public setitrmodeone
{
public:
    setitr* setA;
    setitr* setB;

    void compute() override
    {
        auto Aitr = setA->getitrpos(false);
        auto Bitr = setB->getitrpos(false);
        pos = -1;
        std::vector<valms> temp {};
        std::vector<valms> tempA {};
        std::vector<valms> tempB {};
        while (!Aitr->ended())
            tempA.push_back(Aitr->getnext());
        while (!Bitr->ended())
            tempB.push_back(Bitr->getnext());
        for (int i = 0; i < tempB.size(); i++)
        {
            valms v = tempB[i];
            bool found = false;
            int j = 0;
            while (!found && j < tempA.size()) {
                valms omitv = tempA[j++];
                found = found || mtareequal(v, omitv);
                /*
                if (v.t == omitv.t)
                    switch (v.t) {
                        case mtbool:
                        case mtdiscrete:
                        case mtcontinuous:
                        found = found || v == omitv;
                        break;
                        case mtset: {
                            auto tmpitr1 = v.seti->getitrpos(false);
                            auto tmpitr2 = omitv.seti->getitrpos(false);
                            found = found || (setsubseteq( tmpitr1, tmpitr2) && setsubseteq( tmpitr2, tmpitr1 ));
                            delete tmpitr1;
                            delete tmpitr2;
                            break;}
                        case mttuple: {
                            auto tmpitr1 = v.seti->getitrpos(false);
                            auto tmpitr2 = omitv.seti->getitrpos(false);
                            found = found || tupleeq( tmpitr1, tmpitr2);
                            delete tmpitr1;
                            delete tmpitr2;
                            break;}
                        default:
                            std::cout << "Unsupported type " << v.t << " in setitrunion\n";
                    }
                */
            }
            if (!found)
                temp.push_back(v);
            else
                tempA.erase(tempA.begin() + j - 1);
        }
        for (auto v2 : tempA)
            temp.push_back(v2);
        totality.clear();
        for (auto v : temp)
            totality.push_back(v);
        computed = true;
        reset();
        delete Aitr;
        delete Bitr;
    }

    setitrsetxor(setitr* a, setitr* b) : setA{a}, setB{b}
    {
        reset();
        compute();
    }

};

inline void fastsetunion( const int maxint1, const int maxint2, const int maxintout, bool* elts1, bool* elts2, bool* out);


class setitrint : public setitrmodeone
{
    public:
    int maxint;
    bool* elts;
    void compute() override
    {
        std::vector<valms> temp {};
        temp.resize(maxint+1);
        int j = 0;
        for (int i = 0; i <= maxint; ++i)
        {
            if (elts[i])
            {
                temp[j].t = measuretype::mtdiscrete;
                temp[j++].v.iv = i;
            }
        }
        totality.resize(j);
        for (int i = 0; i < j; ++i)
            totality[i] = temp[i];
        computed = true;
        reset();
    }
    void setmaxint( const int maxintin )
    {
        delete elts;
        maxint = maxintin;
        if (maxint >= 0)
        {
            elts = (bool*)malloc((maxint+1)*sizeof(bool));
            // memset(elts, true, (maxint+1)*sizeof(bool));
            for (int i = 0; i < maxint+1; ++i)
                elts[i] = true;
        } else
        {
            elts = nullptr;
            maxint = -1;
        }
        computed = false;
        totality.clear();
        reset();
    }
    virtual bool iselt( valms v ) {
        if (!computed)
            compute();
        return elts[v.v.iv];
    }
    setitrint(const int maxintin) : elts{nullptr}
    {
        setmaxint(maxintin);
        t = mtdiscrete;
        reset();
    }
    setitrint(const int maxintin, bool* eltsin)
    {
        maxint = maxintin;
        elts = eltsin;
        t = mtdiscrete;
        computed = false;
        reset();
    }
    ~setitrint() {
         delete elts;
    }

    std::unique_ptr<setitr> clone() override {
        bool* eltscopy = new bool[maxint+1];
        for (int i = 0; i < maxint+1; ++i)
            eltscopy[i] = elts[i];
        return std::make_unique<setitrint>(maxint,eltscopy);
    }

};


template<typename T>
class setitrtuple : public setitrmodeone
{
public:
    T* elts = nullptr;
    int length;
    // int maxelt = -1;

    virtual valms assignvalms( T elt )
    {
        std::cerr << "Abstract ancestor assignvalms called\n";
        valms v; v.t = mtbool; v.v.bv = false; return v;
    }

    void compute() override
    {
        // if (!computed)
        // {
            computed = true;
            totality.resize(length);
            for (int i = 0; i < length; ++i) {
                totality[i] = assignvalms(elts[i]);
                // maxelt = (i == 0 || elts[i] > maxelt) ? elts[i] : maxelt;
            }
            reset();
        // }
    }
    void setlength( const int lengthin )
    {
        delete elts;
        length = lengthin;
        if (length > 0)
        {
            elts = (T*)malloc(length*sizeof(T));
            // memset(elts, true, (maxint+1)*sizeof(T));
        } else
            elts = nullptr;
        computed = false;
        // totality.clear();
        reset();
    }
    setitrtuple(const int lengthin) : elts(nullptr)
    {
        setlength(lengthin);
        reset();
    }
    setitrtuple(const int lengthin, T* eltsin) : elts(eltsin), length(lengthin)
    {
        reset();
    }
    setitrtuple(std::vector<T>& vecin)
    {
        setlength(vecin.size());
        for (int i = 0; i < length; ++i)
            elts[i] = vecin[i];
        reset();
    }
    ~setitrtuple() {
         delete elts;
    }
    std::unique_ptr<setitr> clone() override {
        compute();
        T* newelts = new T[length];
        for (int i = 0; i < length; ++i)
            newelts[i] = elts[i];
        return std::make_unique<setitrtuple<T>>(length,newelts);
    }

};

template<>
inline valms setitrtuple<LONGINT>::assignvalms( LONGINT elt ) {
    valms v;
    v.t = mtdiscrete;
    v.v.iv = elt;
    return v;
}
template<>
inline valms setitrtuple<int>::assignvalms( int elt ) {
    valms v;
    v.t = mtdiscrete;
    v.v.iv = elt;
    return v;
}
template<>
inline valms setitrtuple<double>::assignvalms( double elt ) {
    valms v;
    v.t = mtcontinuous;
    v.v.dv = elt;
    return v;
}
template<>
inline valms setitrtuple<bool>::assignvalms( bool elt ) {
    valms v;
    v.t = mtbool;
    v.v.bv = elt;
    return v;
}

template<typename T>
class setitrtuple2d : public setitrtuple<setitrtuple<T>*>
{
public:
    valms assignvalms( setitrtuple<T>* elt )
    {
        valms v; v.t = mttuple; v.seti = elt; return v;
    }
    setitrtuple2d(std::vector<setitrtuple<T>*>& vecin) : setitrtuple<setitrtuple<T>*>(vecin) {}
};

class setitrintpair : public setitrmodeone
{
protected:
    int inta;
    int intb;
    public:
    void compute() override
    {
        totality.resize(2);
        totality[0].t = mtdiscrete;
        totality[1].t = mtdiscrete;
        totality[0].v.iv = inta;
        totality[1].v.iv = intb;
        computed = true;
    }
    public:
    setitrintpair(int intain, int intbin) : inta{intain}, intb{intbin} {}
};

/*
class setitrintpair : public setitrint
{
protected:
    int inta;
    int intb;
public:
    void compute() override
    {
        memset(elts,false,sizeof(bool)*(maxint+1));
        elts[inta] = true;
        elts[intb] = true;
        // totality.resize(2);
        // totality[0].t = mtdiscrete;
        // totality[1].t = mtdiscrete;
        // totality[0].v.iv = inta;
        // totality[1].v.iv = intb;
        // computed = true;
        setitrint::compute();
    }
public:
    setitrintpair(int intain, int intbin) : inta{intain}, intb{intbin}, setitrint(intain > intbin ? intain : intbin) {}
};*/


class setitrint2d : public setitrmodeone {
public:
    setitrint* itrint;
    int dim1;
    int dim2;
    void compute() override {
        std::vector<valms> temp;
        temp.resize(dim1*dim2);
        int k = 0;
        for (int i = 0; i < dim1; ++i)
            for (int j = 0; j < dim2; ++j) {
                if (itrint->elts[i*dim2 + j]) {
                    valms v;
                    v.t = mtset;
                    v.seti = new setitrintpair(i,j);
                    // v.seti->usecount++;
                    temp[k++] = v;
                }
            }

        temp.resize(k);
        // for (auto v : totality)
            // delete v.seti;
        totality.resize(temp.size());
        int i = 0;
        for (auto v : temp)
            totality[i++] = v;

        computed = true;
        reset();
    }
    setitrint2d( int dim1in, int dim2in) : dim1{dim1in}, dim2{dim2in}, itrint{new setitrint(dim1in*dim2in-1)} {}
    setitrint2d( int dim1in, int dim2in, bool* elts) : dim1{dim1in}, dim2{dim2in}, itrint{new setitrint(dim1in*dim2in - 1, elts)} {}
    setitrint2d( int dim1in, int dim2in, setitrint* itrintin ) : dim1{dim1in}, dim2{dim2in}, itrint{itrintin} {}
    ~setitrint2d()
    {
        delete itrint;
    }
};
inline void demirrorelts( const int dim1, bool* elts) {
    for (int i = 0; i < dim1; ++i)
        for (int j = 0; j < i; ++j)
            elts[i*dim1 + j] = false;
}
class setitrint2dsymmetric : public setitrint2d {
public:
    void compute() override {
        // setitrint2d::compute();
        // the below is almost identical to the inherited... just a bit faster on the inner for loop

        std::vector<valms> temp;
        temp.resize(dim1*dim2);
        int k = 0;
        for (int i = 0; i+1 < dim1; ++i)
            for (int j = i+1; j < dim2; ++j) {
                if (itrint->elts[i*dim2 + j]) {
                    valms v;
                    v.t = mtset;
                    v.seti = new setitrintpair(i,j);
                    // v.seti->usecount++;
                    temp[k++] = v;
                }
            }

        temp.resize(k);
        // for (auto v : totality)
            // delete v.seti;
        totality.resize(temp.size());
        int i = 0;
        for (auto v : temp)
            totality[i++] = v;

        computed = true;
        reset();
    }
    setitrint2dsymmetric(int dim1in) : setitrint2d(dim1in,dim1in)
    {

    }
    setitrint2dsymmetric(int dim1in, bool* eltsin) : setitrint2d(dim1in,dim1in,new bool[dim1in*dim1in])
    {
        memcpy(this->itrint->elts,eltsin,dim1*dim1*sizeof(bool));
        demirrorelts(dim1,this->itrint->elts);
    }
    setitrint2dsymmetric(int dim1in, setitrint* itrintin ) : setitrint2d(dim1in,dim1in, itrintin) {}
    ~setitrint2dsymmetric() {

        // for (auto v : totality)
            // delete v.seti;
    }
    std::unique_ptr<setitr> clone() override {
        bool* newelts = new bool[dim1*dim2];
        for (int i = 0; i < dim1; ++i)
            for (int j = 0; j < dim2; ++j)
                newelts[i*dim2 + j] = itrint->elts[i*dim2 + j];
        return std::make_unique<setitrint2dsymmetric>(dim1,newelts);
    }


};

class setitrsubset : public setitr {
public:
    setitrint* itrint {};
    itrpos* superset {};

    /* void setsuperset( itrpos* supersetposin )
    {
        superset = supersetposin;
        itrint->setmaxint(superset->getsize() - 1);
        reset();
    } */


    LONGINT getsize() override
    {
        return itrint->getsize();
    }

    valms getnext() override
    {
        if (pos+1 < totality.size())
            return totality[++pos];

        if (!itrint->computed)
            itrint->compute();
        valms res;
        int superpos = -1;
        if (!itrint->ended())
            superpos = itrint->totality[++pos].v.iv;
        if (superpos >= 0)
        {
            if (superset->pos+1 > superpos)
                res = superset->parent->totality[superpos];
            else
            {
                while (superset->pos+1 < superpos+1 && !superset->ended())
                    res = superset->getnext();
                if (superpos > superset->pos)
                {
                    std::cout << "Error in setitrsubset, parent size exceeded\n";
                    exit(1);
                }
            }
        } else
        {
            std::cout << "Error itrbool totality item is negative, in pass to setitrsubset" << std::endl;
        }
        // std::cout << "res.t == " << res.t << std::endl;
        totality.resize(pos + 1);
        if (pos >= 0)
            totality[pos] = res;
        return res;
        // may add error catching code here
    }
    void reset() override
    {
        // superset->reset();
        // itrint->reset();
        pos = -1;
    }
    bool ended() override
    {
        if (itrint->computed)
            return pos + 1 >= itrint->totality.size();
        else
            return pos + 1 >= itrint->getsize();
    }
    setitrsubset(itrpos* supersetin) : superset{supersetin}, itrint{new setitrint(supersetin->getsize() - 1)}
    {
        superset->parent->usecount++;
        t = superset->parent->t;
        pos = -1;
        reset();
    };
    setitrsubset(itrpos* supersetin, setitrint* itrintin) : superset{supersetin}, itrint{itrintin} {
        superset->parent->usecount++;
        t = superset->parent->t;
        pos = -1;
        reset();
    }
    setitrsubset() : superset{}, itrint{new setitrint(-1)}
    {
        t = mtdiscrete;
        pos = -1;
        reset();
    };
    ~setitrsubset() {
        superset->parent->usecount--;
        delete itrint;
    }
    std::unique_ptr<setitr> clone() override {
        return std::make_unique<setitrsubset>(superset,itrint);
    }

};

inline void fastsetunion( const int maxint1, const int maxint2, const int maxintout, bool* elts1, bool* elts2, bool* out) {
    if (maxint1 > 0)
        memcpy(out,elts1,(maxint1+1)*sizeof(bool));
    // for (int i = 0; i <= maxint1; ++i)
    //    out[i] = elts1[i];
     for (int i = 0; i <= maxint2; ++i)
         out[i] = out[i] || elts2[i];
}
inline void fastsetintersection( const int maxint1, const int maxint2, const int maxintout, bool* elts1, bool* elts2, bool* out) {
    for (int i = 0; i <= maxintout; ++i)
        out[i] = elts1[i] && elts2[i];
}
inline void fastsetminus( const int maxint1, const int maxint2, const int maxintout, bool* elts1, bool* elts2, bool* out) {
    int i;
    for (i = 0; i <= maxintout; ++i)
        out[i] = elts1[i] && !elts2[i];
    if (i <= maxint1)
        memcpy(out+i,elts1+i,(maxint1+1 - i)*sizeof(bool));
    // for ( ; i <= maxint1; ++i)
    //    out[i] = elts1[i];
}
inline void fastsetxor( const int maxint1, const int maxint2, const int maxintout, bool* elts1, bool* elts2, bool* out) {
    if (maxint1 <= maxint2) {
        int i;
        for (i = 0; i <= maxint1; ++i)
            out[i] = elts1[i] != elts2[i];
        if (i <= maxint2)
            memcpy(out+i,elts2 + i,(maxint2+1 - i)*sizeof(bool));
        // for (; i <= maxint2; ++i)
        //    out[i] =  elts2[i];
    } else {
        int i;
        for (i = 0; i <= maxint2; ++i)
            out[i] = elts1[i] != elts2[i];
        if (i <= maxint1)
            memcpy(out+i,elts1 + i,(maxint1+1 - i)*sizeof(bool));
        // for (; i <= maxint1; ++i)
        //     out[i] =  elts1[i];
    }
}
inline bool fastsetsubset( const int maxint1, const int maxint2, bool* elts1, bool* elts2) {
    if (maxint1 <= maxint2) {
        int i;
        for (i = 0; i <= maxint1; ++i)
            if (elts1[i] && !elts2[i])
                return false;
    } else {
        int i;
        for (i = 0; i <= maxint2; ++i)
            if (elts1[i] && !elts2[i])
                return false;
        for (; i <= maxint1; ++i)
            if (elts1[i])
                return false;
    }
    return true;
}
inline bool fastsetpropersubset( const int maxint1, const int maxint2, bool* elts1, bool* elts2) {
    bool diff = false;
    if (maxint1 <= maxint2) {
        int i;
        for (i = 0; i <= maxint1; ++i)
            if (!elts2[i]) {
                if (elts1[i])
                    return false;
            } else
                if (!elts1[i])
                    diff = true;
        for (; i <= maxint2 && !diff; ++i)
            diff = elts2[i];
    } else {
        int i;
        for (i = 0; i <= maxint2; ++i)
            if (!elts2[i]) {
                if (elts1[i])
                    return false;
            } else
                if (!elts1[i])
                    diff = true;
        for (; i <= maxint1; ++i)
            if (elts1[i])
                return false;
    }
    return diff;
}
inline bool fastsetequals( const int maxint1, const int maxint2, bool* elts1, bool* elts2) {
    if (maxint1 <= maxint2) {
        int i;
        for (i = 0; i <= maxint1; ++i)
            if (elts1[i] != elts2[i])
                return false;
        for (; i <= maxint2; ++i)
            if (elts2[i])
                return false;
    } else {
        int i;
        for (i = 0; i <= maxint2; ++i)
            if (elts1[i] != elts2[i])
                return false;
        for (; i <= maxint1; ++i)
            if (elts1[i])
                return false;
    }
    return true;
}
inline bool fastsetmeet( const int maxint1, const int maxint2, bool* elts1, bool* elts2) {
    if (maxint1 <= maxint2) {
        int i;
        for (i = 0; i <= maxint1; ++i)
            if (elts1[i] && elts2[i])
                return true;
    } else {
        int i;
        for (i = 0; i <= maxint2; ++i)
            if (elts1[i] && elts2[i])
                return true;
    }
    return false;
}
inline bool fastboolsetops( setitrint* setA, setitrint* setB, const formulaoperator fo ) {
    int maxintA = setA->maxint;
    int maxintB = setB->maxint;
    switch (fo) {
        case formulaoperator::folte:
            return fastsetsubset( maxintA, maxintB, setA->elts, setB->elts );
        case formulaoperator::folt:
            return fastsetpropersubset( maxintA, maxintB, setA->elts, setB->elts );
        case formulaoperator::fogte:
            return fastsetsubset( maxintB, maxintA, setB->elts, setA->elts );
        case formulaoperator::fogt:
            return fastsetpropersubset( maxintB, maxintA, setB->elts, setA->elts );
        case formulaoperator::foe:
            return fastsetequals( maxintA, maxintB, setA->elts, setB->elts );
        case formulaoperator::fone:
            return !fastsetequals( maxintA, maxintB, setA->elts, setB->elts );
        case formulaoperator::fomeet:
            return fastsetmeet( maxintA, maxintB, setA->elts, setB->elts );
        case formulaoperator::fodisjoint:
            return !fastsetmeet( maxintA, maxintB, setA->elts, setB->elts );
    }
    return false;
}
inline setitrint* fastsetops( setitrint* setA, setitrint* setB, const formulaoperator fo ) {
    auto maxintA = setA->maxint;
    auto maxintB = setB->maxint;
    int maxintout;
    switch (fo) {
        case formulaoperator::fodupeunion:
        case formulaoperator::founion:
        case formulaoperator::fosetxor:
            maxintout = maxintA >= maxintB ? maxintA : maxintB;
            break;
        case formulaoperator::fointersection:
            maxintout = maxintA <= maxintB ? maxintA : maxintB;
            break;
        case formulaoperator::fosetminus:
            maxintout = maxintA;
            break;
        default:
            std::cerr << "Cannot call fastsetops with non-set operator\n";
    }
    auto out = new setitrint( maxintout );
    switch (fo) {
        case formulaoperator::fodupeunion:
        case formulaoperator::founion:
            fastsetunion( maxintA, maxintB, maxintout, setA->elts, setB->elts, out->elts );
            break;
        case formulaoperator::fointersection:
            fastsetintersection( maxintA, maxintB, maxintout, setA->elts, setB->elts, out->elts );
            break;
        case formulaoperator::fosetminus:
            fastsetminus( maxintA, maxintB, maxintout, setA->elts, setB->elts, out->elts );
            break;
        case formulaoperator::fosetxor:
            fastsetxor( maxintA, maxintB, maxintout, setA->elts, setB->elts, out->elts );
            break;
        default:
            std::cerr << "Cannot call fastsetops with non-set operator\n";
    }
    out->computed = false;
    out->reset();
    return out;
}
/* the tuple union is an appending */
template<typename T>
inline void fasttupleunion( const int lengthA, const int lengthB, const int length, T* eltsA, T* eltsB, T* out) {
    memcpy(out, eltsA, lengthA * sizeof(T));
    memcpy(out + lengthA, eltsB, lengthB * sizeof(T));
}
template<typename T>
inline void fasttuplesetminus( const int lengthA, const int lengthB, int& length, T* eltsA, T* eltsB, T* out) {
    // bool deprecated[lengthA]; won't compile on MSVC
    bool* deprecated = (bool*)malloc(lengthA*sizeof(bool));
    memset(deprecated, false, lengthA * sizeof(T));
    for (int i = 0; i < lengthA; ++i)
        for (int j = 0; !deprecated[i] && j < lengthB; ++j) {
            deprecated[i] = deprecated[i] || (eltsA[i] == eltsB[j]);
        }
    int pos = 0;
    length = 0;
    for (int i = 0; i < lengthA; ++i)
        if (!deprecated[i]) {
           out[pos++] = eltsA[i];
           length = pos;
        }
    delete deprecated;
}
template<typename T>
inline void fasttupleintersection( const int lengthA, const int lengthB, int& length, T* eltsA, T* eltsB, T* out) {
// the convention here is that the "tuple" on the right be treated as a set, so this is like subtracting its complement
    // bool deprecated[lengthA]; won't compile in MSV
    bool* deprecated = (bool*)malloc(lengthA*sizeof(bool));
    // memset(deprecated, true, lengthA * sizeof(bool));
    for (int i = 0; i < lengthA; ++i)
        deprecated[i] = true;
    for (int i = 0; i < lengthA; ++i)
        for (int j = 0; deprecated[i] && j < lengthB; ++j) {
            deprecated[i] = deprecated[i] && (eltsA[i] != eltsB[j]);
        }
    int pos = 0;
    length = 0;
    for (int i = 0; i < lengthA; ++i)
        if (!deprecated[i]) {
           out[pos++] = eltsA[i];
           length = pos;
        }
    delete deprecated;
}
template<typename T>
inline bool fasttuplemeet( const int lengthA, const int lengthB, const int n, T* eltsA, T* eltsB) {
    const int length = lengthA < lengthB ? lengthA : lengthB;
    int j = 0;
    for (auto i = 0; i < length; i++) {
        if (eltsA[i] == eltsB[i]) {
            ++j;
            if (j >= n)
                return true;
        }
    }
    return false;
}
template<typename T>
inline bool fasttupledisjoint( const int lengthA, const int lengthB, const int n, T* eltsA, T* eltsB) {
    return !fasttuplemeet( lengthA, lengthB, n, eltsA, eltsB );
}
template<typename T>
inline bool fasttupleequal( const int lengthA, const int lengthB, T* eltsA, T* eltsB) {
    if (lengthA != lengthB)
        return false;
    for (auto i = 0; i < lengthA; ++i) {
        if (eltsA[i] != eltsB[i])
            return false;
    }
    return true;
}
template<typename T>
inline bool fasttupleinitialsegment( const int lengthA, const int lengthB, T* eltsA, T* eltsB ) {
    bool res = lengthA <= lengthB;
    for (int i = 0; res && i < lengthA; i++) {
        res = res && eltsA[i] == eltsB[i];
    }
    return res;
}
inline bool slowtupleinitialsegment( itrpos* tupleA, itrpos* tupleB ) {
    auto itrA = tupleA;
    auto itrB = tupleB;
    while (!itrA->ended()) {
        if (itrB->ended())
            return false;
        valms v = itrA->getnext();
        valms w = itrB->getnext();
        if (!mtareequal( v, w ))
            return false;
    }
    return true;
}
inline bool slowtuplemeet( itrpos* tupleA, itrpos* tupleB, const int n ) {
    int cnt = 0;
    tupleA->reset();
    tupleB->reset();
    while (!tupleA->ended()) {
        auto a = tupleA->getnext();
        while (!tupleB->ended()) {
            auto b = tupleB->getnext();
            if (mtareequal( a, b )) {
                cnt++;
                if (cnt >= n)
                   return true;
            }
        }
    }
    return false;
}
inline bool slowtupledisjoint( itrpos* tupleA, itrpos* tupleB, const int n ) {
    return !slowtuplemeet( tupleA, tupleB, n );
}
template<typename T>
inline bool fastbooltupleops( setitrtuple<T>* tupleA, setitrtuple<T>* tupleB, const formulaoperator fo ) {
    auto lengthA = tupleA->length;
    auto lengthB = tupleB->length;
    switch (fo) {
        case formulaoperator::folte:
            return fasttupleinitialsegment<T>( lengthA, lengthB, tupleA->elts, tupleB->elts );
        case formulaoperator::folt:
            return lengthA < lengthB && fasttupleinitialsegment<T>( lengthA, lengthB, tupleA->elts, tupleB->elts );
        case formulaoperator::fogte:
            return fasttupleinitialsegment<T>( lengthB, lengthA, tupleB->elts, tupleA->elts );
        case formulaoperator::fogt:
            return lengthB < lengthA && fasttupleinitialsegment<T>( lengthB, lengthA, tupleB->elts, tupleA->elts );
        case formulaoperator::foe:
            return fasttupleequal<T>( lengthA, lengthB, tupleA->elts, tupleB->elts );
        case formulaoperator::fone:
            return !fasttupleequal<T>( lengthA, lengthB, tupleA->elts, tupleB->elts );
        case formulaoperator::fomeet:
            return fasttuplemeet<T>( lengthA, lengthB, 1, tupleA->elts, tupleB->elts );
        case formulaoperator::fodisjoint:
            return fasttupledisjoint<T>( lengthA, lengthB, 1, tupleA->elts, tupleB->elts );
        default:
            std::cout << "Non-tuple operation applied to tuple\n";
    }
    return false;
}
template<typename T>
inline setitrtuple<T>* fasttupleops( setitrtuple<T>* tupleA, setitrtuple<T>* tupleB, const formulaoperator fo ) {
    auto lengthA = tupleA->length;
    auto lengthB = tupleB->length;
    int length;
    switch (fo) {
        case formulaoperator::fodupeunion:
        case formulaoperator::founion:
            length = lengthA + lengthB;
            break;
        case formulaoperator::fosetminus:
            length = lengthA; // actually, as of now it is computed in fasttuplesetminus
            break;
        case formulaoperator::fointersection:
            length = lengthA < lengthB ? lengthA : lengthB; // actually, as of now it is computed in fasttupleintersection
            break;
        default:
            std::cerr << "Cannot call fasttupleops with non-tuple operator\n";
    }
    auto out = new setitrtuple<T>(length);
    switch (fo) {
        case formulaoperator::fodupeunion:
        case formulaoperator::founion:
            fasttupleunion<T>( lengthA, lengthB, length, tupleA->elts, tupleB->elts, out->elts );
            break;
        case formulaoperator::fosetminus:
            fasttuplesetminus<T>( lengthA, lengthB, length, tupleA->elts, tupleB->elts, out->elts );
            out->length = length;
            break;
        case formulaoperator::fointersection:
            fasttupleintersection<T>( lengthA, lengthB, length, tupleA->elts, tupleB->elts, out->elts );
            out->length = length;
            break;
    }
    out->computed = false;
    out->reset();
    return out;
}
class setitrabstractops : public setitrmodeone {
public:
    virtual int setopunioncount( const int cutoff, const formulaoperator fo ) {std::cout << "Error: abstract empty method called\n"; return -1;}
    virtual int setopintersectioncount( const int cutoff, const formulaoperator fo ) {std::cout << "Error: abstract empty method called\n"; return -1;}
    virtual setitr* setops( const formulaoperator fo ) {auto out = new setitrint(-1); return out;};
    virtual bool boolsetops( const formulaoperator fo ) {return false;};
};
class setitrfastop : public setitrabstractops
{
public:
    setitr* superset;
    setitrint* cast;
    virtual bool iselt( valms v )
    {
        return v.t == mtdiscrete && cast->maxint >= v.v.iv && cast->elts[v.v.iv];
    }
    setitrfastop( setitrint* castin, setitr* supersetin ) : cast(castin), superset(supersetin) {};
    setitrfastop( setitrint* castin ) : cast(castin), superset(nullptr) {};
};
class setitrfast2dsymmetricop : public setitrabstractops
{
public:
    setitrint2dsymmetric* cast;
    virtual bool iselt( valms v )
    {
        if (v.t != mtset && v.t != mttuple)
            return false;
        if (v.seti->getsize() != 2)
            return false;
        auto itr = v.seti->getitrpos(false);
        auto one = itr->getnext();
        auto two = itr->getnext();
        delete itr;
        if (one.v.iv > two.v.iv)
        {
            auto temp = one.v.iv;
            one.v.iv = two.v.iv;
            two.v.iv = temp;
        }
        return one.t == mtdiscrete && two.t == mtdiscrete && cast->itrint->elts[one.v.iv*(cast->dim1) + two.v.iv];
    }
    setitrfast2dsymmetricop( setitrint2dsymmetric* castin ) : cast(castin) {};
};
class setitrfastops : public setitrabstractops {
public:
    setitrint* castA;
    setitrint* castB;

    setitr* setops( const formulaoperator fo )  override {
        auto out = fastsetops( castA, castB, fo );
        return out;
    }
    bool boolsetops( const formulaoperator fo ) override {
        return fastboolsetops( castA, castB, fo );
    }
    setitrfastops( setitrint* castAin, setitrint* castBin ) : castA{castAin}, castB{castBin} {}
};
class setitrfastpluralops : public setitrabstractops {
public:
    std::vector<setitrint*> casts;
    // setitr* superset;

    setitrint* setops( const formulaoperator fo )  override {
        LONGINT maxint;
        switch (fo) {
        case formulaoperator::foqdupeunion:
        case formulaoperator::foqunion: {
            maxint = -1;
            for (auto c : casts)
                maxint = maxint > c->maxint ? maxint : c->maxint;
            break; }
        case formulaoperator::foqintersection: {
            if (casts.size() > 0)
                maxint = casts[0]->maxint;
            else
                maxint = -1;
            for (auto c : casts)
               maxint = maxint < c->maxint ? maxint : c->maxint;
            break; }
        default: std::cerr << "No support for fast plural set ops other than union and intersection\n";
            maxint = -1;
            exit(1);
        }
        auto out = new setitrint( maxint );
        switch (fo) {
        case formulaoperator::foqdupeunion:
        case formulaoperator::foqunion: {
            memset(out->elts,false,sizeof(bool)*(maxint + 1));
            for (auto i = 0; i <= maxint; ++i)
                for (auto j = 0; j < casts.size(); ++j)
                    if (casts[j]->maxint >= i)
                        if (casts[j]->elts[i]) {
                            out->elts[i] = true;
                            break;
                        }
            break;
        }
        case formulaoperator::foqintersection: {
            // memset(out->elts,true,sizeof(bool)*(maxint + 1));
            for (int i = 0; i < maxint+1; ++i)
                out->elts[i] = true;
            for (auto i = 0; i <= maxint; ++i)
                for (auto j = 0; j < casts.size(); ++j)
                    if (!casts[j]->elts[i]) {
                        out->elts[i] = false;
                        break;
                    }
            break;
        }

        }
        if (casts.size() < 1) {
            // std::cout << "Less than one set passed to plural ops\n";
        }
        setitrint* res;
        // res = new setitrsubset(superset->getitrpos(true),out);
        res = out;
        out->reset();
        out->compute();
        return res;
    }
    int setopunioncount( const int cutoff, const formulaoperator fo ) override {
        if (fo != formulaoperator::founion) {
            std::cerr << "No support for plural set bool ops other than for 'meet' and 'disjoint'; try pairwise (iv)\n";
            return 0;
        }
        int maxsz = 0;
        if (casts.size() > 0)
            maxsz = casts[0]->maxint +1;
        for (int i = 1; i < casts.size(); ++i)
            maxsz = maxsz > casts[i]->maxint+1 ? maxsz : casts[i]->maxint + 1;

        bool* elts = new bool[maxsz];
        memset( elts, false, sizeof(bool) * maxsz );
        for (int j = 0; j < casts.size(); ++j) {
            for (int i = 0; i <= casts[j]->maxint; ++i) {
                elts[i] = elts[i] || casts[j]->elts[i];
            }
        }
        int cnt = 0;
        for (int i = 0; i < maxsz; ++i) {
            if (elts[i]) {
                ++cnt;
                if (cnt >= cutoff && cutoff != -1)
                    break;
            }
        }
        delete elts;
        return cnt;
    }
    int setopintersectioncount( const int cutoff, const formulaoperator fo ) override {
        if (fo != formulaoperator::fointersection) {
            std::cerr << "No support for plural set bool ops other than for 'meet' and 'disjoint'; try pairwise (iii)\n";
            return 0;
        }
        int minsz;
        if (casts.size() > 0)
            minsz = casts[0]->maxint +1;
        for (int i = 1; i < casts.size(); i++)
            minsz = minsz < casts[i]->maxint+1 ? minsz : casts[i]->maxint + 1;

        bool* elts = new bool[minsz];
        int cnt = 0;
        // memset( elts, true, sizeof(bool) * minsz );
        for (int i = 0; i < minsz; ++i)
            elts[i] = true;
        for (int i = 0; i < minsz; ++i) {
            for (int j = 0; j < casts.size(); ++j) {
                elts[i] = elts[i] && casts[j]->elts[i];
            }
            if (elts[i]) {
                ++cnt;
                if (cnt >= cutoff && cutoff != -1)
                    break;
            }
        }
        delete elts;
        return cnt;
    }
    bool boolsetops( const formulaoperator fo ) override {
        if (casts.size() < 2) {
            std::cerr << "Less than two sets passed to plural bool ops\n";
            return false;
        }
        if (fo != formulaoperator::fomeet && fo != formulaoperator::fodisjoint) {
            std::cerr << "No support for plural set bool ops other than for 'meet' and 'disjoint'; try pairwise (ii)\n";
            return false;
        }
        if (fo == formulaoperator::fomeet)
            return setopintersectioncount( 1, formulaoperator::fointersection ) > 0 ? true : false;
        else
            return setopintersectioncount(1, formulaoperator::fointersection ) < 1 ? true : false;
    }
    // setitrfastpluralops( std::vector<setitrint*> castsin, setitr* supersetin ) : casts{castsin}, superset{supersetin} {}
    // setitrfastpluralops( std::vector<setitrint*> castsin, LONGINT maxintin ) : casts{castsin}, superset{nullptr}, maxint{maxintin} {}
    setitrfastpluralops( std::vector<setitrint*> castsin ) : casts{castsin} {}
};

template<typename T>
class setitrtuplefastpluralops : public setitrabstractops {
public:
    std::vector<setitrtuple<T>*> casts;
    // setitr* superset;

    setitrtuple<T>* setops( const formulaoperator fo )  override {
        LONGINT length;
        switch (fo) {
        case formulaoperator::foqdupeunion:
        case formulaoperator::foqunion: {
            length = 0;
            for (auto c : casts)
                length += c->length;
            break; }
        case formulaoperator::foqintersection: {
            if (casts.size() > 0)
                length = casts[0]->length;
            else
                length = 0;
            break; }
        default: std::cerr << "No support for fast plural tuple ops other than union and intersection\n";
            length = 0;
            exit(1);
        }
        auto out = new setitrtuple<T>( length );
        switch (fo) {
        case formulaoperator::foqdupeunion:
        case formulaoperator::foqunion: {
            memset(out->elts,false,sizeof(T)*length);
            int pos = 0;
            for (auto j = 0; j < casts.size(); ++j)
                for (auto i = 0; i < casts[j]->length; ++i)
                    out->elts[pos++] = casts[j]->elts[i];
            break;
        }
        case formulaoperator::foqintersection: {
            // memset(out->elts,true,sizeof(bool)*(maxint + 1));
            std::cerr << "No support for BIGCAP of tuples. Try using TupletoSet. Proceeding with zero tuple.\n";
            memset(out->elts,0,sizeof(T)*length);
            break;
        }

        }
        if (casts.size() < 1) {
            // std::cout << "Less than one set passed to plural ops\n";
        }
        setitrtuple<T>* res;
        // res = new setitrsubset(superset->getitrpos(true),out);
        res = out;
        out->reset();
        out->compute();
        return res;
    }

    int setopunioncount( const int cutoff, const formulaoperator fo ) override {
        int length = 0;
        for (auto c : casts)
            length += c->length;
        return length;
    }
    int setopintersectioncount( const int cutoff, const formulaoperator fo ) override {
        if (casts.size() > 0)
            return casts[0]->length;
        return 0;
    }

    bool boolsetops( const formulaoperator fo ) override {
        if (casts.size() < 2) {
            std::cerr << "Less than two sets passed to tuple plural bool ops\n";
            return false;
        }
        if (fo != formulaoperator::fomeet && fo != formulaoperator::fodisjoint) {
            std::cerr << "No support for plural tuple bool ops other than for 'meet' and 'disjoint'; try pairwise (ii)\n";
            return false;
        }
        if (fo == formulaoperator::fomeet)
            return setopintersectioncount( 1, formulaoperator::fointersection ) > 0 ? true : false;
        else
            return setopintersectioncount(1, formulaoperator::fointersection ) < 1 ? true : false;
    }
    // setitrfastpluralops( std::vector<setitrint*> castsin, setitr* supersetin ) : casts{castsin}, superset{supersetin} {}
    // setitrfastpluralops( std::vector<setitrint*> castsin, LONGINT maxintin ) : casts{castsin}, superset{nullptr}, maxint{maxintin} {}
    setitrtuplefastpluralops( std::vector<setitrtuple<T>*> castsin ) : casts{castsin} {}
};

class setitrfastpluralssops : public setitrabstractops {
public:
    std::vector<setitrsubset*> castsss;
    setitrfastpluralops* fastpluralops {};
    setitr* superset;

    bool boolsetops( const formulaoperator fo )  override {
        return fastpluralops->boolsetops( fo );
    }
    int setopunioncount( const int max, const formulaoperator fo ) override {
        return fastpluralops->setopunioncount( max, fo );
    }
    int setopintersectioncount( const int min, const formulaoperator fo ) override {
        return fastpluralops->setopintersectioncount( min, fo );
    }
    setitr* setops( const formulaoperator fo ) override {
        return fastpluralops->setops( fo );
    }

    setitrfastpluralssops( std::vector<setitrsubset*>& castsssin, setitr* supersetin ) : castsss{castsssin}, superset{supersetin} {
        std::vector<setitrint*> casts {};
        for (auto s : castsss)
            casts.push_back(s->itrint);
        fastpluralops = new setitrfastpluralops(casts);
    }
    ~setitrfastpluralssops() {
        delete fastpluralops;
    }
};
class setitrfastssops : public setitrabstractops {
public:
    setitrsubset* castAss;
    setitrsubset* castBss;

    setitr* setops( const formulaoperator fo )  override {
        auto itrint = fastsetops( castAss->itrint, castBss->itrint, fo );
        auto out = new setitrsubset( castAss->superset, itrint );
        return out;
    }
    bool boolsetops( const formulaoperator fo ) override {
        return fastboolsetops( castAss->itrint, castBss->itrint, fo );
    }
    setitrfastssops( setitrsubset* castAssin, setitrsubset* castBssin ) : castAss{castAssin}, castBss{castBssin} {}
};

class setitrfastplural2dops : public setitrabstractops {
public:
    std::vector<setitrint2d*> casts2d;
    setitrfastpluralops* fastpluralops {};
    int dim1 = 0, dim2 = 0;

    bool boolsetops( const formulaoperator fo )  override {
        return fastpluralops->boolsetops( fo );
    }

    int setopintersectioncount( const int min, const formulaoperator fo ) override {
        return fastpluralops->setopintersectioncount( min, fo );
    }
    setitr* setops( const formulaoperator fo ) override {
        auto res = fastpluralops->setops( fo );
        auto out = new setitrint2dsymmetric(dim1,res);
        return out;
    }

    setitrfastplural2dops( std::vector<setitrint2d*>& casts2d ) : casts2d{casts2d} {
        std::vector<setitrint*> casts {};
        for (auto s : casts2d)
            casts.push_back(s->itrint);
        if (casts2d.size() > 0)
        {
            dim1 = casts2d[0]->dim1;
            dim2 = casts2d[0]->dim2;
        }
        fastpluralops = new setitrfastpluralops(casts);
    }
    ~setitrfastplural2dops() {
        delete fastpluralops;
    }
};


class setitrfast2dops : public setitrabstractops {
public:
    setitrint2d* castA2d;
    setitrint2d* castB2d;

    setitr* setops( const formulaoperator fo )  override {
        auto itrint = fastsetops( castA2d->itrint, castB2d->itrint, fo );
        int m = castA2d->dim1;
        if (m*m != itrint->maxint + 1)
            m = castB2d->dim1; // fussy but need to recover the newly sized square
        auto out = new setitrint2dsymmetric( m, itrint );
        return out;
    }
    bool boolsetops( const formulaoperator fo ) override {
        return fastboolsetops( castA2d->itrint, castB2d->itrint, fo );
    }
    setitrfast2dops( setitrint2d* castA2din, setitrint2d* castB2din ) : castA2d{castA2din}, castB2d{castB2din} {}
};
class setitrslowop : public setitrabstractops
{
public:
    setitr* cast;
    virtual bool iselt( valms v )
    {
        auto pos = cast->getitrpos(false);
        pos->reset();
        bool match = false;
        while ( !match && !pos->ended())
        {
            auto v2 = pos->getnext();
            match = match || mtareequalgenerous( v ,v2);
        }
        delete pos;
        return match;
    }
    setitrslowop( setitr* castin ) : cast(castin) {};
};

class setitrslowops : public setitrabstractops {
public:
    setitr* setA;
    setitr* setB;
    setitr* setops( const formulaoperator fo ) override {
        switch (fo) {
            case formulaoperator::founion:
                return new setitrunion( setA, setB );
            case formulaoperator::fodupeunion:
                return new setitrdupeunion( setA, setB );
            case formulaoperator::fointersection:
                return new setitrintersection( setA, setB );
            case formulaoperator::fosetminus:
                return new setitrsetminus( setA, setB );
            case formulaoperator::fosetxor:
                return new setitrsetxor( setA, setB );
            default:
                std::cout << "setops (slow) called with non-set operator\n";
                return new setitrunion( setA, setB );
        }
    }
    bool boolsetops( const formulaoperator fo ) override {
        auto tmpitrA = setA->getitrpos(false);
        auto tmpitrB = setB->getitrpos(false);
        bool out;
        switch (fo) {
            case formulaoperator::folte:
                out = setsubseteq( tmpitrA, tmpitrB );
                break;
            case formulaoperator::folt:
                out = setsubseteq( tmpitrA, tmpitrB ) && !setsubseteq( tmpitrB, tmpitrA );
                break;
            case formulaoperator::fogte:
                out = setsubseteq( tmpitrB, tmpitrA );
                break;
            case formulaoperator::fogt:
                out = setsubseteq( tmpitrB, tmpitrA ) && !setsubseteq( tmpitrA, tmpitrB );
                break;
            case formulaoperator::foe:
                out = setsubseteq( tmpitrB, tmpitrA ) && setsubseteq( tmpitrA, tmpitrB );
                break;
            case formulaoperator::fone:
                out = !setsubseteq( tmpitrB, tmpitrA ) || !setsubseteq( tmpitrA, tmpitrB );
                break;
            case formulaoperator::fomeet: {
                auto tmp = new setitrintersection( setA, setB );
                out = tmp->getsize() > 0;
                delete tmp;
                break;}
            case formulaoperator::fodisjoint: {
                auto tmp = new setitrintersection( setA, setB );
                out = tmp->getsize() == 0;
                delete tmp;
                break;}
            default:
                std::cout << "boolsetops (slow) called with non-set or non boolean operator\n";
                break;
        }
        delete tmpitrA;
        delete tmpitrB;
        return out;
    }
    setitrslowops( setitr* setAin, setitr* setBin ) : setA{setAin}, setB{setBin} {}
};
class setitrslowpluralops : public setitrabstractops {
public:
    std::vector<setitr*> sets;
    setitr* setops( const formulaoperator fo ) override {

        setitr* res = nullptr;
        if (!sets.empty())
            res = sets.back();
        switch (fo) {
            case formulaoperator::foqunion:
                res = new setitrpluralunion( sets );
                break;
            case formulaoperator::foqdupeunion:
                res = new setitrpluraldupeunion( sets );
                break;
            case formulaoperator::foqintersection:
                    // for (int i = sets.size() - 2; i >= 0; --i)
                        // res = new setitrintersection( res, sets[i] );
                    res = new setitrpluralintersection( sets );
                    break;

            default:
                std::cerr << "setitrslowpluralops (slow) called with unsupported operator\n";
                exit(1);
                break;
        }
        return res;
    }

    int setopunioncount( const int cutoff, const formulaoperator fo ) override {
        if (fo != formulaoperator::founion) {
            std::cout << "No support for plural set bool ops other than for 'meet' and 'disjoint'; try pairwise (i)\n";
            return 0;
        }

        std::vector<setitr*> out {};
        if (sets.size() > 1)
            out.push_back( new setitrunion(sets[0], sets[1]) );
        else {
            std::cout << "Empty sets in slowpluralops\n";
            return 0;
        }
        int cnt = out[0]->getsize();
        for (int j = 2; j < sets.size() && cnt < cutoff; ++j) {
            out.push_back(new setitrunion(out[out.size()-1],sets[j]));
            cnt = out[out.size()-1]->getsize();
            if (cnt >= cutoff && cutoff != -1)
                break;
        }
        for (auto s : out)
            delete s;
        return cnt;
    }

    int setopintersectioncount( const int cutoff, const formulaoperator fo ) override {
        if (fo != formulaoperator::fointersection) {
            std::cout << "No support for plural set bool ops other than for 'cup' and 'cap'; try pairwise\n";
            return 0;
        }

        std::vector<setitr*> out {};
        if (sets.size() > 1)
            out.push_back( new setitrintersection(sets[0], sets[1]) );
        int cnt = out[0]->getsize();
        for (int j = 2; j < sets.size() && cnt >= cutoff; ++j) {
            out.push_back(new setitrintersection(out[out.size()-1],sets[j]));
            cnt = out[out.size()-1]->getsize();
            if (cnt < cutoff && cutoff != -1)
                break;
        }
        for (auto s : out)
            delete s;
        return cnt;
    }
    bool boolsetops( const formulaoperator fo ) override {
        if (sets.size() < 2) {
            std::cout << "Less than two sets passed to plural bool ops\n";
            return false;
        }
        if (fo != formulaoperator::fomeet && fo != formulaoperator::fodisjoint) {
            std::cout << "No support for plural set bool ops other than for 'meet' and 'disjoint'; try pairwise\n";
            return false;
        }
        if (fo == formulaoperator::fomeet)
            return setopintersectioncount( 1, formulaoperator::fointersection ) > 0 ? true : false;
        else
            return setopintersectioncount(1, formulaoperator::fointersection ) < 1 ? true : false;
    }
    setitrslowpluralops( std::vector<setitr*> setsin ) : sets{setsin} {}
};
class setitrtupleslowpluralops : public setitrabstractops {
public:
    std::vector<setitr*> tuples;
    setitr* setops( const formulaoperator fo ) override {

        setitr* res;
        if (tuples.empty())
            res = new setitrmodeone();
        else
            res = tuples.back();
        switch (fo) {
            case formulaoperator::foqunion:
            case formulaoperator::foqdupeunion:
                {
                    int i = tuples.size() - 1;
                    if (i > 0)
                    {
                        i--;
                        while (i >= 0)
                        {
                            auto setB = tuples[i--];
                            res = new setitrtupleappend(res, setB);
                        }
                    }
                    return res;
                    break;
                }
            case formulaoperator::foqintersection:
                {
                    std::cerr << "No support for plural tuple intersection (BIGCAP)\n";
                    return res;
                    break;
                }
            default:
                std::cerr << "setpluralops (slow) called with unsupported operator\n";
                exit(1);
                break;
        }
        return res;
    }

    int setopunioncount( const int cutoff, const formulaoperator fo ) override {
        int length = 0;
        for (auto c : tuples)
            length += c->getsize();
        return length;
    }
    int setopintersectioncount( const int cutoff, const formulaoperator fo ) override {
        if (tuples.size() > 0)
            return tuples[0]->getsize();
        return 0;
    }

    bool boolsetops( const formulaoperator fo ) override {
        if (tuples.size() < 2) {
            std::cerr << "Less than two sets passed to tuple plural bool ops\n";
            return false;
        }
        if (fo != formulaoperator::fomeet && fo != formulaoperator::fodisjoint) {
            std::cerr << "No support for plural tuple bool ops other than for 'meet' and 'disjoint'; try pairwise (ii)\n";
            return false;
        }
        if (fo == formulaoperator::fomeet)
            return setopintersectioncount( 1, formulaoperator::fointersection ) > 0 ? true : false;
        else
            return setopintersectioncount(1, formulaoperator::fointersection ) < 1 ? true : false;
    }


    setitrtupleslowpluralops( std::vector<setitr*> tuplesin ) : tuples{tuplesin} {}
};

template<typename T>
class setitrtuplefastops : public setitrabstractops {
public:
    setitrtuple<T>* castA;
    setitrtuple<T>* castB;

    setitr* setops( const formulaoperator fo )  override {
        auto out = fasttupleops<T>( castA, castB, fo );
        return out;
    }
    bool boolsetops( const formulaoperator fo ) override {
        return fastbooltupleops<T>( castA, castB, fo );
    }
    setitrtuplefastops( setitrtuple<T>* castAin, setitrtuple<T>* castBin ) : castA{castAin}, castB{castBin} {}
};
/*
class setitrtuplefastssops : public setitrabstractops {
public:
    setitrsubset* castAss;
    setitrsubset* castBss;

    setitr* setops( const formulaoperator fo )  override {
        auto itrint = fasttupleops( castAss->itrint, castBss->itrint, fo );
        auto out = new setitrsubset( castAss->superset, itrint );
        return out;
    }
    bool boolsetops( const formulaoperator fo ) override {
        return fastbooltupleops( castAss->itrint, castBss->itrint, fo );
    }
    setitrtuplefastssops( setitrsubset* castAssin, setitrsubset* castBssin ) : castAss{castAssin}, castBss{castBssin} {}
};*/
class setitrtupleslowops : public setitrabstractops {
public:
    setitr* setA;
    setitr* setB;
    setitr* setops( const formulaoperator fo )  override {
        switch (fo) {
            case formulaoperator::founion:
            case formulaoperator::fodupeunion:
                return new setitrtupleappend( setA, setB );
            case formulaoperator::fosetminus:
                return new setitrsetminus( setA, setB );
            case formulaoperator::fointersection:
                return new setitrintersection( setA, setB );
            default:
                std::cout << "tupleops (slow) called with non-set operator\n";
                return new setitrunion( setA, setB );
        }
    }
    bool boolsetops( const formulaoperator fo ) override {
        auto tmpitrA = setA->getitrpos(false);
        auto tmpitrB = setB->getitrpos(false);
        bool out;
        switch (fo) {
            case formulaoperator::folte:
                out = slowtupleinitialsegment( tmpitrA, tmpitrB );
                break;
            case formulaoperator::folt:
                out = slowtupleinitialsegment( tmpitrA, tmpitrB ) && tmpitrA->getsize() < tmpitrB->getsize();
                break;
            case formulaoperator::fogte:
                out = slowtupleinitialsegment( tmpitrB, tmpitrA );
                break;
            case formulaoperator::fogt:
                out = slowtupleinitialsegment( tmpitrB, tmpitrA ) && tmpitrB->getsize() < tmpitrA->getsize();
                break;
            case formulaoperator::foe:
                out = slowtupleinitialsegment( tmpitrA, tmpitrB ) && tmpitrB->getsize() == tmpitrA->getsize();
                break;
            case formulaoperator::fone:
                out = !slowtupleinitialsegment( tmpitrA, tmpitrB ) || tmpitrB->getsize() != tmpitrA->getsize();
                break;
            case formulaoperator::fodisjoint:
                out = !slowtuplemeet( tmpitrA, tmpitrB, 1 );
                break;
            case formulaoperator::fomeet:
                out = slowtuplemeet( tmpitrA, tmpitrB, 1 );
                break;

            default:
                std::cout << "tuple boolsetops (slow) called with non-set or non boolean operator\n";
                break;
        }
        delete tmpitrA;
        delete tmpitrB;
        return out;
    }
    setitrtupleslowops( setitr* setAin, setitr* setBin ) : setA{setAin}, setB{setBin} {}
};

inline setitrabstractops* getsetitrop( setitr* set ) {
    if (setitrint2dsymmetric* cast2d = dynamic_cast<setitrint2dsymmetric*>(set))
         return new setitrfast2dsymmetricop( cast2d );
     if (setitrint* cast = dynamic_cast<setitrint*>(set))
         return new setitrfastop( cast );
    // if (setitrsubset* castss = dynamic_cast<setitrsubset*>(set))
        // return new setitrfastssop( castss );
    return new setitrslowop( set );
}

inline setitrabstractops* getsetitrops( setitr* setA, setitr* setB ) {

    if (setitrint2dsymmetric* castA2d = dynamic_cast<setitrint2dsymmetric*>(setA))
        if (setitrint2dsymmetric* castB2d = dynamic_cast<setitrint2dsymmetric*>(setB))
            if (castA2d->dim1 == castB2d->dim1 && castA2d->dim2 == castB2d->dim2)
                return new setitrfast2dops( castA2d, castB2d );
     if (setitrint* castA = dynamic_cast<setitrint*>(setA))
        if (setitrint* castB = dynamic_cast<setitrint*>(setB))
            return new setitrfastops( castA, castB );
    /* if (setitrsubset* castAss = dynamic_cast<setitrsubset*>(setA))
        if (setitrsubset* castBss = dynamic_cast<setitrsubset*>(setB))
            if (castAss->superset->parent == castBss->superset->parent)
                return new setitrfastssops( castAss, castBss ); */
    return new setitrslowops( setA, setB );
}
inline setitrabstractops* getsetitrpluralops( std::vector<setitr*> sets ) {
    bool all = true;
    int i = 0;
    bool aretheytuples = false;

    std::vector<setitrint2d*> casts2d {};
    while (all && i < sets.size()) {
        if (setitrint2dsymmetric* cast2d = dynamic_cast<setitrint2dsymmetric*>(sets[i]))
            casts2d.push_back(cast2d);
        else
            all = false;
        ++i;
    }
    if (all && sets.size() > 0) {
        bool samedims = true;
        for (int i = 0; i+1 < casts2d.size() && samedims; ++i)
            samedims = samedims && casts2d[i]->dim1 == casts2d[i+1]->dim1 && casts2d[i]->dim2 == casts2d[i+1]->dim2;
        if (samedims)
            return new setitrfastplural2dops( casts2d );
    }

    all = true;
    i = 0;
    std::vector<setitrint*> casts {};
    while (all && i < sets.size()) {
        if (setitrint* cast = dynamic_cast<setitrint*>(sets[i]))
        {
            casts.push_back(cast);
        } else
            all = false;
        ++i;
    }
    if (all && sets.size() > 0)
        return new setitrfastpluralops( casts );
    all = true;
    i = 0;
    std::vector<setitrtuple<int>*> casttuples {};
    while (all && i < sets.size()) {
        if (setitrtuple<int>* cast = dynamic_cast<setitrtuple<int>*>(sets[i]))
        {
            casttuples.push_back(cast);
        } else
            all = false;
        ++i;
    }
    if (all && sets.size() > 0)
        return new setitrtuplefastpluralops<int>( casttuples );

/*
    all = true;
    i = 0;
    std::vector<setitrsubset*> castsss {};
    while (all && i < sets.size()) {
        if (setitrsubset* castss = dynamic_cast<setitrsubset*>(sets[i]))
            castsss.push_back(castss);
        else
            all = false;
        ++i;
    }
    if (all) {
        bool sameparent = true;
        for (int i = 0; i+1 < castsss.size() && sameparent; ++i)
            sameparent = sameparent && (castsss[i]->superset->parent == castsss[i+1]->superset->parent);
        if (sameparent && castsss.size() > 0)
            return new setitrfastpluralssops( castsss, castsss[0]->superset->parent );
    }*/
    return new setitrslowpluralops( sets );
}

inline setitrabstractops* getsetitrtuplepluralops( std::vector<setitr*> sets ) {
    bool all = true;
    int i = 0;

    std::vector<setitrtuple<int>*> casttuples {};
    while (all && i < sets.size()) {
        if (setitrtuple<int>* cast = dynamic_cast<setitrtuple<int>*>(sets[i]))
        {
            casttuples.push_back(cast);
        } else
            all = false;
        ++i;
    }
    if (all && sets.size() > 0)
        return new setitrtuplefastpluralops<int>( casttuples );

/*
    all = true;
    i = 0;
    std::vector<setitrsubset*> castsss {};
    while (all && i < sets.size()) {
        if (setitrsubset* castss = dynamic_cast<setitrsubset*>(sets[i]))
            castsss.push_back(castss);
        else
            all = false;
        ++i;
    }
    if (all) {
        bool sameparent = true;
        for (int i = 0; i+1 < castsss.size() && sameparent; ++i)
            sameparent = sameparent && (castsss[i]->superset->parent == castsss[i+1]->superset->parent);
        if (sameparent && castsss.size() > 0)
            return new setitrfastpluralssops( castsss, castsss[0]->superset->parent );
    }*/

    return new setitrtupleslowpluralops( sets );
}


inline setitrabstractops* gettupleops( setitr* setA, setitr* setB ) {

    if (setitrtuple<int>* castA = dynamic_cast<setitrtuple<int>*>(setA))
        if (setitrtuple<int>* castB = dynamic_cast<setitrtuple<int>*>(setB))
            return new setitrtuplefastops<int>( castA, castB );
    if (setitrtuple<bool>* castA = dynamic_cast<setitrtuple<bool>*>(setA))
        if (setitrtuple<bool>* castB = dynamic_cast<setitrtuple<bool>*>(setB))
            return new setitrtuplefastops<bool>( castA, castB );
    if (setitrtuple<double>* castA = dynamic_cast<setitrtuple<double>*>(setA))
        if (setitrtuple<double>* castB = dynamic_cast<setitrtuple<double>*>(setB))
            return new setitrtuplefastops<double>( castA, castB );
/*
    if (setitrint* castA = dynamic_cast<setitrint*>(setA))
        if (setitrint* castB = dynamic_cast<setitrint*>(setB))
            return new setitrtuplefastops<int>( castA, castB );
    if (setitrsubset* castAss = dynamic_cast<setitrsubset*>(setA))
        if (setitrsubset* castBss = dynamic_cast<setitrsubset*>(setB))
            if (castAss->superset->parent == castBss->superset->parent)
                return new setitrtuplefastssops( castAss, castBss );*/
    return new setitrtupleslowops( setA, setB );
}

class setitrset : public setitrmodeone
{
    public:
    setitrset( const std::vector<valms>& totalityin)
    {
        totality = totalityin;
        computed = true;
        pos = -1;
    }
    setitrset()
    {
        totality.clear();
        computed = true;
        pos = -1;
    }
};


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

/*
class setitrcp : public setitr
// cross-product
{
public:
    itrpos* setA;
    itrpos* setB;

    virtual int getsize() {return setA->getsize() * setB->getsize();}

    virtual void reset()
    {
        pos = -1;
        setA->reset();
        setB->reset();
    }
    virtual bool ended() {return setA->ended() && setB->ended();}
    virtual valms getnext()
    {
        valms r;
        r.t = mttuple;
        std::vector<valms> temp;
        temp.resize(2);
        if (setA->pos + 1 <= 0)
        {
            if (!setA->ended())
                temp[0] = setA->getnext();
            else
            {
                std::cout << "setitrcp error position past end of setA\n";
            }
            setB->reset();
        }
        if (!setB->ended())
        {
            temp.push_back(setB->getnext());
            r.seti = new setitrvalmstuple(temp);
        } else
        {
            if (!setA->ended())
            {
                temp[0] = setA->getnext();;
                setB->reset();
                if (!setB->ended())
                    temp[1] = setB->getnext();
                else
                {
                    std::cout << "setitrcp error position past end of setB\n";
                }
            }
        }
        if (++pos >= totality.size())
            totality.push_back(r);
        return totality[pos];
    }
    setitrcp(setitr* Ain, setitr* Bin) : setA{Ain->getitrpos(false)}, setB{Bin->getitrpos(false)} {}
    ~setitrcp()
    {
        delete setA;
        delete setB;
        for (auto t : totality)
            delete t.seti;
    }
};
*/

/*
class setitredges : public setitr
{
public:
    int posa = -1;
    int posb = -1;
    graphtype* g;
    int getsize() override
    {
        return edgecnt(g);
    }

    void reset() override
    {
        pos = -1;
        posa = -1;
        posb = -1;
    }

    bool ended() override {return posa >= g->dim-2 && posb >= g->dim-1; }
    valms getnext() override
    {
        if (++pos < totality.size())
            return totality[pos];
        valms r;
        r.t = mtset;
        int tmpposa = posa;
        int tmpposb = posb;
        while (tmpposa < g->dim-2 || tmpposb < g->dim-1)
        {
            if (tmpposa >= tmpposb-1)
            {
                while (tmpposa >= tmpposb-1)
                    ++tmpposb;
                tmpposa = 0;
            }
            else
                ++tmpposa;
            if (g->adjacencymatrix[tmpposa*g->dim + tmpposb])
            {
                posa = tmpposa;
                posb = tmpposb;
                r.seti = new setitrintpair(posa, posb);
                totality.resize(pos+1);
                totality[pos] = r;
                return r;
            }
        }
        r.seti = new setitrintpair(posa, posb);
        posa = tmpposa;
        posb = tmpposb;
        return r;
    }
    setitredges( graphtype* gin ) : g{gin} {}
};
*/


inline int lookup_variable( const std::string& tok, const namedparams& context) {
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
    const std::map<std::string,std::pair<double (*)(std::vector<double>&),int>>* fnptrs = &global_fnptrs  );

class evalformula
{
protected:
    void preprocessbindvariablenames( formulaclass* fc, namedparams& context );
    std::vector<setitr*> tocleanup {};

public:
    unsigned thread_count = std::thread::hardware_concurrency();
    int threadcountforeval = 1;
    graphtype* g {};
    std::vector<std::vector<valms>> literals {{}};
    std::map<std::string,std::pair<double (*)(std::vector<double>&),int>>*fnptrs = &global_fnptrs;

    virtual valms evalbin( params& ps ) {valms v; return v;}
    virtual valms evalpslit( const int idx, namedparams& context, neighborstype* subgraph, params& ps );
    virtual valms evalvariable( variablestruct& v, const namedparams& context, const std::vector<int>& vidxin );
    virtual valms evalvariablederef( variablestruct& v, const namedparams& context, const std::vector<int>& vidxin );
    virtual valms eval( formulaclass& fc, namedparams& context, const int threadnumber );

    evalformula() {}
    virtual ~evalformula()
    {
        // cleanup(out.t == mtset || out.t == mttuple ? out.seti : nullptr);
    }

};

// outdated by map in math.cu
// inline bool quantifierops( const formulaoperator fo );


inline bool searchfcforvariable( formulaclass* fc, std::vector<std::string> bound = {});

inline valms to_mtbool( const valms v )
{
    valms res;
    res.t = mtbool;
    switch (v.t)
    {
    case mtbool:
        {
            res.v.bv = v.v.bv;
            break;
        }
    case mtdiscrete:
        {
            res.v.bv = (bool)v.v.iv;
            break;
        }
    case mtcontinuous:
        {
            res.v.bv = (bool)v.v.dv;
            break;
        }
    default:
        std::cout << "Not yet implemented to_mtbool type\n";
        res.v.bv = false;
        break;
    }
    return res;
}

inline valms to_mtdiscrete( const valms v )
{
    valms res;
    res.t = mtdiscrete;
    switch (v.t)
    {
    case mtbool:
        res.v.iv = v.v.bv ? 1 : 0;
        break;
    case mtdiscrete:
        res.v.iv = v.v.iv;
        break;
    case mtcontinuous:
        res.v.iv = v.v.dv;
        break;
    default:
        std::cout << "Not yet implemented to_mtdiscrete type\n";
        break;
    }
    return res;
}

inline valms to_mtcontinuous( const valms v )
{
    valms res;
    res.t = mtcontinuous;
    switch (v.t)
    {
    case mtbool:
        res.v.dv = v.v.bv;
        break;
    case mtdiscrete:
        res.v.dv = v.v.iv;
        break;
    case mtcontinuous:
        res.v.dv = v.v.dv;
        break;
    default:
        std::cout << "Not yet implemented to_mtcontinuous type\n";
        break;
    }
    return res;
}


inline void mtconvertboolto( const bool vin, valms& vout )
{
    switch (vout.t)
    {
        case mtbool: vout.v.bv = vin;
            break;
        case mtdiscrete: vout.v.iv = vin ? 1 : 0;
            break;
        case mtcontinuous: vout.v.dv = vin ? 1 : 0;
            break;
        case mtset: vout.seti = vin ? new setitrint(1) : new setitrint(0);
            break;
        case mttuple: vout.seti = vin ? new setitrint(1) : new setitrint(0);
            break;
        case mtstring: vout.v.rv = new std::string(vin ? "true" : "false");
            break;
        case mtgraph: {
            auto g = new graphtype(vin ? 1 : 0);
            zerograph(g);
            vout.v.nsv = new neighborstype(g);
            break;
        }
        case mtuncast: {
            valms v;
            v.t = mtbool;
            v.v.bv = vin;
            vout.t = mtbool;
            mtconverttobool(v,vout.v.bv);
            break;
        }
    }
}
inline void mtconvertdiscreteto( const LONGINT vin, valms& vout )
{
    switch (vout.t)
    {
    case mtbool: vout.v.bv = vin != 0 ? true : false;
        break;
    case mtdiscrete: vout.v.iv = vin;
        break;
    case mtcontinuous: vout.v.dv = vin != 0 ? 1 : 0;
        break;
    case mtset: vout.seti = new setitrint(vin-1);
        break;
    case mttuple: vout.seti = new setitrint(vin-1);
        break;
    case mtstring: vout.v.rv = new std::string(std::to_string(vin));
        break;
    case mtgraph: {
        auto g = new graphtype(vin);
        zerograph(g);
        vout.v.nsv = new neighborstype(g);
        break;
        }
    case mtuncast: {
        valms v;
        v.t = mtdiscrete;
        v.v.iv = vin;
        vout.t = mtdiscrete;
        mtconverttodiscrete(v,vout.v.iv);
        break;
    }
    }
}
inline void mtconvertcontinuousto( const double vin, valms& vout )
{
    switch (vout.t)
    {
    case mtbool: vout.v.bv = abs(vin) >= ABSCUTOFF ? true : false;
        break;
    case mtdiscrete: vout.v.iv = (int)vin;
        break;
    case mtcontinuous: vout.v.dv = vin;
        break;
    case mtset: vout.seti = new setitrint((int)vin - 1);
        break;
    case mttuple: vout.seti = new setitrint((int)vin - 1);
        break;
    case mtstring: vout.v.rv = new std::string(std::to_string(vin));
        break;
    case mtgraph: {
        auto g = new graphtype((int)vin);
        zerograph(g);
        vout.v.nsv = new neighborstype(g);
        break;
    }
    case mtuncast: {
        valms v;
        v.t = mtcontinuous;
        v.v.dv = vin;
        vout.t = mtcontinuous;
        mtconverttocontinuous(v,vout.v.dv);
        break;
    }
    }
}
inline void mtconvertsetto( setitr* vin, valms& vout )
{
    switch (vout.t) {
        case mtbool: vout.v.bv = vin->getsize() > 0 ? true : false;
            break;
        case mtdiscrete: vout.v.iv = vin->getsize();
            break;
        case mtcontinuous: vout.v.dv = vin->getsize();
            break;
        case mtset: vout.seti = vin;
            break;
        case mttuple: vout.seti = vin;
            break;
        case mtstring: vout.v.rv = new std::string("{ SET of size " + std::to_string(vin->getsize()) + "}");
            break;
        case mtgraph: {
            /* First count how many vertices */

            auto pos = vin->getitrpos(false);
            pos->reset();

            std::vector<valms> tempvertices {};
            std::vector<int> tempedges {};
            while (!pos->ended())
            {
                auto edge = pos->getnext();
                edge.seti->reset();
                auto v1 = edge.seti->getnext();
                auto v2 = edge.seti->getnext();
                tempvertices.push_back(v1);
                tempvertices.push_back(v2);
                tempedges.push_back(tempvertices.size()-1);
                tempedges.push_back(tempvertices.size()-2);
            }
            std::vector<valms> vertices {};
            std::vector<int> vertexindices {};
            vertexindices.resize(tempvertices.size());
            for (int i = 0; i < tempvertices.size(); ++i)
            {
                bool found = false;
                int j;
                for (j = 0; !found && j < vertices.size(); ++j)
                    found = mtareequal(tempvertices[i], vertices[j]);
                if (!found)
                {
                    vertices.push_back(tempvertices[i]);
                    vertexindices[i] = vertices.size()-1;
                } else
                {
                    vertexindices[i] = j-1;
                }
            }

            delete pos;

            int dim = vertices.size();
            auto g = new graphtype(dim);
            memset(g->adjacencymatrix,false,dim*dim*sizeof(bool));
            for (int i = 0; i < vertexindices.size(); ++i)
                for (int j = i+1; j < vertexindices.size(); ++j) {
                    if (tempedges[i] == j || tempedges[j] == i)
                    {
                        g->adjacencymatrix[vertexindices[i]*dim + vertexindices[j]] = true;
                        g->adjacencymatrix[vertexindices[j]*dim + vertexindices[i]] = true;
                    }
                }
            vout.v.nsv = new neighbors(g);
            break;
        }
        case mtuncast: {
            valms v;
            v.t = mtset;
            v.seti = vin;
            vout.t = mtset;
            mtconverttoset(v,vout.seti);
            break;
        }
    }
}
inline void mtconverttupleto( setitr* vin, valms& vout )
{
    switch (vout.t)
    {
    case mtbool: vout.v.bv = vin->getsize() > 0 ? true : false;
        break;
    case mtdiscrete: vout.v.iv = vin->getsize();
        break;
    case mtcontinuous: vout.v.dv = vin->getsize();
        break;
    case mtset: vout.seti = vin;
        break;
    case mttuple: vout.seti = vin;
        break;
    case mtstring: vout.v.rv = new std::string("< TUPLE of size " + std::to_string(vin->getsize()) + ">");
        break;
    case mtgraph: {
        auto g = new graphtype(vin->getsize());
        zerograph(g);
        vout.v.nsv = new neighborstype(g);
        break;
    }
    case mtuncast: {
        valms v;
        v.t = mttuple;
        v.seti = vin;
        vout.t = mttuple;
        mtconverttotuple(v,vout.seti);
        break;
    }
    }
}
inline void mtconvertstringto( std::string* vin, valms& vout )
{
    switch (vout.t)
    {
    case mtbool: vout.v.bv = stoi(*vin) != 0 ? true : false;
        break;
    case mtdiscrete: vout.v.iv = stoi(*vin);
        break;
    case mtcontinuous: vout.v.dv = stod(*vin);
        break;
    case mtset:
    case mttuple: {
        const std::regex r2 {"([[:alpha:]]\\w*)"};
        std::vector<valms> out2 {};
        for (std::sregex_iterator p2(vin->begin(),vin->end(),r2); p2!=std::sregex_iterator{}; ++p2)
        {
            valms v;
            v.t = mtstring;
            v.v.rv = new std::string;
            *v.v.rv = (*p2)[1];
            out2.push_back(v);
        }
        vout.seti = new setitrmodeone(out2);
        break;
    }
    case mtstring:
        {
            vout.v.rv = vin;
            break;
        }
    case mtgraph:
        {
            std::vector<std::string> temp {};
            temp.push_back(*vin);
            auto g = igraphstyle(temp);
            vout.v.nsv = new neighbors(g);
            break;
        }
    }
}
inline void mtconvertgraphto( neighborstype* vin, valms& vout )
{
    switch (vout.t)
    {
    case mtbool: vout.v.dv = vin->g->dim > 0 ? true : false;
        break;
    case mtdiscrete: vout.v.iv = vin->g->dim;
        break;
    case mtcontinuous: vout.v.dv = vin->g->dim;
        break;
    case mtset:
    case mttuple:
        {
            std::vector<valms> out2 {};
            int dim = vin->g->dim;
            if (vin->g->vertexlabels.size() == dim)
                for (int i = 0; i < dim; ++i)
                {
                    valms v;
                    v.t = mtstring;
                    v.v.rv = new std::string(vin->g->vertexlabels[i]);
                    out2.push_back(v);
                }
                else
                for (int i = 0; i < dim; ++i)
                {
                    valms v;
                    v.t = mtstring;
                    v.v.rv = new std::string(std::to_string(i));
                    out2.push_back(v);
                }
            vout.seti = new setitrmodeone(out2);
            break;
        }
    case mtstring: {
        std::stringstream ss {};
        osmachinereadablegraph(ss,vin->g);
        vout.v.rv = new std::string(ss.str());
        break;
    }
    case mtgraph: vout.v.nsv = vin;
        break;
    }
}
inline void mtconverttobool( const valms& vin, bool& vout )
{
    switch (vin.t)
    {
    case mtbool: vout = vin.v.bv; break;
    case mtdiscrete: vout = vin.v.iv != 0 ? true : false; break;
    case mtcontinuous: vout = abs(vin.v.dv) >= ABSCUTOFF ? true : false; break;
    case mtset:
    case mttuple: vout = vin.seti->getsize() > 0 ? true : false; break;
    case mtstring: vout = stoi(*vin.v.rv) != 0 ? true : false; break;
    case mtgraph: vout = vin.v.nsv->g->dim > 0 ? true : false; break;
    case mtuncast: mtconverttobool(*vin.uv,vout); break;
    }
}
inline void mtconverttodiscrete( const valms& vin, LONGINT& vout )
{
    switch (vin.t)
    {
    case mtbool: vout = (int)vin.v.bv; break;
    case mtdiscrete: vout = vin.v.iv; break;
    case mtcontinuous: vout = (int)vin.v.dv; break;
    case mtset:
    case mttuple: vout = vin.seti->getsize(); break;
    case mtstring: vout = stoi(*vin.v.rv); break;
    case mtgraph: vout = vin.v.nsv->g->dim; break;
    case mtuncast: mtconverttodiscrete(*vin.uv,vout); break;
    }
}
inline void mtconverttocontinuous( const valms& vin, double& vout )
{
    switch (vin.t)
    {
    case mtbool: vout = vin.v.bv ? 1 : 0; break;
    case mtdiscrete: vout = vin.v.iv; break;
    case mtcontinuous: vout = vin.v.dv; break;
    case mtset:
    case mttuple: vout = vin.seti->getsize(); break;
    case mtstring: vout = stod(*vin.v.rv); break;
    case mtgraph: vout = vin.v.nsv->g->dim; break;
    case mtuncast: mtconverttocontinuous(*vin.uv,vout); break;
    }
}
inline void mtroundtodiscrete( const valms& vin, LONGINT& vout )
{
    switch (vin.t)
    {
    case mtbool: vout = (int)vin.v.bv; break;
    case mtdiscrete: vout = vin.v.iv; break;
    case mtcontinuous: vout = std::round(vin.v.dv); break;
    case mtset:
    case mttuple: vout = vin.seti->getsize(); break;
    case mtstring: vout = stoi(*vin.v.rv); break;
    case mtgraph: vout = vin.v.nsv->g->dim; break;
    case mtuncast: mtconverttodiscrete(*vin.uv,vout); break;
    }
}

inline void mtconverttoset( const valms& vin, setitr*& vout )
{
    switch (vin.t) {
        case mtbool: {vout = vin.v.bv ? new setitrint(0) : new setitrint(-1); break;}
        case mtdiscrete: {
            vout = new setitrint(vin.v.iv-1); break; // verify works with any negative not just -1
        }
        case mtcontinuous: {vout = new setitrint((int)vin.v.dv-1); break;}
        case mtset:
        case mttuple: vout = vin.seti; break;
        case mtstring:
        {
            const std::regex r2 {"([[:alpha:]]\\w*)"};
            std::vector<valms> out2 {};
            for (std::sregex_iterator p2(vin.v.rv->begin(),vin.v.rv->end(),r2); p2!=std::sregex_iterator{}; ++p2)
            {
                valms v {};
                v.t = mtstring;
                v.v.rv = new std::string((*p2)[1]);
                out2.push_back(v);
            }
            vout = new setitrmodeone(out2);
            break;
        }
        case mtgraph:
        {
            vout = new setitrint(vin.v.nsv->g->dim); break;
            break;
        }
        case mtuncast:
        {
            mtconverttoset(*vin.uv,vout);
            break;
        }
    }
}
inline void mtconverttotuple( const valms& vin, setitr*& vout )
{
    switch (vin.t)
    {
    case mtbool: {vout = vin.v.bv ? new setitrint(0) : new setitrint(-1); break;}
    case mtdiscrete: {vout = new setitrint(vin.v.iv-1); break;} // verify works with any negative not just -1
    case mtcontinuous: {vout = new setitrint((int)vin.v.dv-1); break;}
    case mtset:
    case mttuple: {vout = vin.seti; break;}
    case mtstring:
        {
            const std::regex r2 {"([[:alpha:]]\\w*)"};
            std::vector<valms> out2 {};
            for (std::sregex_iterator p2(vin.v.rv->begin(),vin.v.rv->end(),r2); p2!=std::sregex_iterator{}; ++p2)
            {
                valms v {};
                v.t = mtstring;
                v.v.rv = new std::string((*p2)[1]);
                out2.push_back(v);
            }
            vout = new setitrmodeone(out2);
            break;
        }
    case mtgraph:
        {
            vout = new setitrint(vin.v.nsv->g->dim); break;
        }
    case mtuncast:
        {
            mtconverttotuple(*vin.uv,vout);
            break;
        }
    }
}
inline void mtconverttostring( const valms& vin, std::string*& vout )
{
    switch (vin.t) {
        case mtbool: *vout = vin.v.bv ? "true" : "false" ; break;
        case mtdiscrete: *vout = std::to_string(vin.v.iv); break;
        case mtcontinuous: *vout = std::to_string(vin.v.dv); break;
        case mtset:
            {
                vout->clear();
                vout = new std::string;
                *vout = "{";
                auto itr = vin.seti->getitrpos(false);
                std::string* s = new std::string;
                auto first = true;
                while (!itr->ended())
                {
                    if (!first)
                    {
                        *vout = *vout + ",";
                    } else
                        first = false;
                    const valms v = itr->getnext();
                    mtconverttostring(v,s);
                    *vout = *vout + *s;
                }
                *vout = *vout + "}";
                delete s;
                delete itr;
                break;
            }
        //*vout = "{ SET of size " + std::to_string(vin.seti->getsize()) + "}"; break;
        case mttuple:
            {
                vout->clear();
                vout = new std::string;
                *vout = "<";
                auto itr = vin.seti->getitrpos(false);
                std::string* s = new std::string;
                auto first = true;
                while (!itr->ended())
                {
                    if (!first)
                    {
                        *vout = *vout + ",";
                    } else
                        first = false;
                    const valms v = itr->getnext();
                    mtconverttostring(v,s);
                    *vout = *vout + *s;
                }
                *vout = *vout + ">";
                delete s;
                delete itr;
                break;
            }
            // *vout = "< TUPLE of size " + std::to_string(vin.seti->getsize()) + ">"; break;
        case mtstring: *vout = *vin.v.rv; break;
        case mtgraph: {
            std::stringstream ss {};
            osmachinereadablegraph(ss,vin.v.nsv->g);
            *vout = ss.str();
            break;
        }
        case mtuncast:
        {
            mtconverttostring(*vin.uv,vout);
            break;
        }
    }

}
inline void mtconverttograph( const valms& vin, neighborstype*& vout )
{
    switch (vin.t) {
        case mtbool: {vout = new neighborstype(new graphtype(vin.v.bv ? 1 : 0)); break;}
        case mtdiscrete: {vout = new neighborstype(new graphtype(vin.v.iv)); break;}
        case mtcontinuous: {vout = new neighborstype(new graphtype((int)vin.v.dv)); break;}
        case mtset:
        case mttuple:
        {
            /* First count how many vertices */

            auto pos = vin.seti->getitrpos(false);
            pos->reset();

            std::vector<valms> tempvertices {};
            std::vector<int> tempedges {};
            while (!pos->ended())
            {
                auto edge = pos->getnext();
                edge.seti->reset();
                auto v1 = edge.seti->getnext();
                auto v2 = edge.seti->getnext();
                tempvertices.push_back(v1);
                tempvertices.push_back(v2);
                tempedges.push_back(tempvertices.size()-1);
                tempedges.push_back(tempvertices.size()-2);
            }
            std::vector<valms> vertices {};
            std::vector<int> vertexindices {};
            vertexindices.resize(tempvertices.size());
            for (int i = 0; i < tempvertices.size(); ++i)
            {
                bool found = false;
                int j;
                for (j = 0; !found && j < vertices.size(); ++j)
                    found = mtareequal(tempvertices[i], vertices[j]);
                if (!found)
                {
                    vertices.push_back(tempvertices[i]);
                    vertexindices[i] = vertices.size()-1;
                } else
                {
                    vertexindices[i] = j-1;
                }
            }

            delete pos;

            int dim = vertices.size();
            auto g = new graphtype(dim);
            memset(g->adjacencymatrix,false,dim*dim*sizeof(bool));
            for (int i = 0; i < vertexindices.size(); ++i)
                for (int j = i+1; j < vertexindices.size(); ++j) {
                    if (tempedges[i] == j || tempedges[j] == i)
                    {
                        g->adjacencymatrix[vertexindices[i]*dim + vertexindices[j]] = true;
                        g->adjacencymatrix[vertexindices[j]*dim + vertexindices[i]] = true;
                    }
                }
            vout = new neighborstype(g);
            break;
        }
        case mtstring:
        {
            std::vector<std::string> temp {};
            temp.push_back(*vin.v.rv);
            auto g = igraphstyle(temp);
            vout = new neighbors(g);
            break;
        }
        case mtgraph: vout = vin.v.nsv;
            break;
        case mtuncast:
        {
            mtconverttograph(*vin.uv,vout);
            break;
        }
    }

}
inline void mtconverttype1( const valms& vin, valms& vout )
{
    switch (vin.t)
    {
        case measuretype::mtbool: mtconvertboolto(vin.v.bv,vout); break;
        case measuretype::mtdiscrete: mtconvertdiscreteto(vin.v.iv,vout); break;
        case measuretype::mtcontinuous: mtconvertcontinuousto(vin.v.dv,vout); break;
        case measuretype::mtset: mtconvertsetto(vin.seti,vout); break;
        case measuretype::mttuple: mtconverttupleto(vin.seti,vout); break;
        case measuretype::mtstring: mtconvertstringto(vin.v.rv,vout); break;
        case measuretype::mtgraph: mtconvertgraphto(vin.v.nsv,vout); break;
        case measuretype::mtuncast: mtconverttype1(*vin.uv,vout); break;
    }

}
inline void mtconverttype2( const valms& vin, valms& vout )
{
    switch (vout.t)
    {
    case measuretype::mtbool: mtconverttobool(vin,vout.v.bv); break;
    case measuretype::mtdiscrete: mtconverttodiscrete(vin,vout.v.iv); break;
    case measuretype::mtcontinuous: mtconverttocontinuous(vin,vout.v.dv); break;
    case measuretype::mtset: mtconverttoset( vin, vout.seti); break;
    case measuretype::mttuple: mtconverttotuple(vin,vout.seti); break;
    case measuretype::mtstring: mtconverttostring(vin,vout.v.rv); break;
    case measuretype::mtgraph: mtconverttograph(vin,vout.v.nsv); break;
    case measuretype::mtuncast: mtconverttype2(*vin.uv,vout); break;
    }
}
inline bool graphsequal( graphtype* g1, graphtype* g2 ) {
// obviously a question of using heavier machinery, as in using graph isomorphisms here...
// also note the code assumes the adjacency matrices are properly formed
    int dim = g1->dim;
    if (dim != g2->dim) return false;
    for (int i = 0; i+1 < dim; ++i)
        for (int j = i+1; j < dim; ++j)
            if (g1->adjacencymatrix[i*dim + j] != g2->adjacencymatrix[i*dim + j])
                return false;
    return true;
}
inline bool mtareequal( const valms& v, const valms& w ) { // initially overloaded the == ops, but this seems more kosher
    if (v.t == mtuncast || w.t == mtuncast) {
        auto vbase = v;
        auto wbase = w;
        while (vbase.t == mtuncast)
            vbase = *vbase.uv;
        while (wbase.t == mtuncast)
            wbase = *wbase.uv;
        return mtareequal(vbase,wbase);
    }

    if (v.t != w.t)
        return false;
    switch (v.t) {
        case mtbool:
        case mtdiscrete:
            return v == w;
        case mtcontinuous:
            return abs(v.v.dv - w.v.dv) < ABSCUTOFF;
        case mtset: {
            auto abstractsetops = getsetitrops( v.seti, w.seti );
            bool res = abstractsetops->boolsetops( formulaoperator::foe );
            delete abstractsetops;
            return res; }
        case mttuple: {
            auto abstracttupleops = gettupleops( v.seti, w.seti );
            bool res = abstracttupleops->boolsetops( formulaoperator::foe );
            delete abstracttupleops;
            return res; }
        case mtstring:
            return *v.v.rv == *w.v.rv;
        case mtgraph:
            return graphsequal( v.v.nsv->g, w.v.nsv->g );
        default: std::cout << "Unsupported type " << v.t << " in mtareequal\n";
        return false;
    }
}

inline bool mtareequalgenerous( const valms& v, const valms& w ) { // initially overloaded the == ops, but this seems more kosher
    if (v.t == mtuncast || w.t == mtuncast) {
        auto vbase = v;
        auto wbase = w;
        while (vbase.t == mtuncast)
            vbase = *vbase.uv;
        while (wbase.t == mtuncast)
            wbase = *wbase.uv;
        return mtareequalgenerous(vbase,wbase);
    }
    // if (v.t != w.t)
    //    return false;

    switch (v.t) {
    case mtbool:
        {
            switch (w.t)
            {
                case mtbool: return v.v.bv == w.v.bv;
                case mtdiscrete: return (v.v.bv && w.v.iv != 0) || (!v.v.bv && w.v.iv == 0);
                case mtcontinuous: return v.v.bv && w.v.dv != 0.0;
            }
            return false;
        }
    case mtdiscrete:
        {
            switch (w.t)
            {
                case mtbool: return (w.v.bv && v.v.iv != 0) || (!w.v.bv && v.v.iv == 0);
                case mtdiscrete: return v.v.iv == w.v.iv;
                case mtcontinuous: return (double)v.v.iv == w.v.dv;
            }
            return false;
        }
    case mtcontinuous:
        {
            switch (w.t)
            {
                case mtbool: return (w.v.bv && v.v.dv != 0.0) || (!w.v.bv && v.v.dv == 0.0);
                case mtdiscrete: return (double)v.v.iv == w.v.dv;
                case mtcontinuous: return v.v.dv == w.v.dv;
            }
            return false;
        }
    case mtset: {
            setitr* temp;
            mtconverttoset(w,temp);
            auto abstractsetops = getsetitrops( v.seti, temp );
            bool res = abstractsetops->boolsetops( formulaoperator::foe );
            delete abstractsetops;
            return res; }
    case mttuple: {
            setitr* temp;
            mtconverttotuple(w,temp);
            auto abstracttupleops = gettupleops( v.seti, temp );
            bool res = abstracttupleops->boolsetops( formulaoperator::foe );
            delete abstracttupleops;
            return res; }
    case mtstring:
        if (w.t == mtstring)
            return *v.v.rv == *w.v.rv;
        return false;
    case mtgraph:
        if (w.t == mtgraph)
            return graphsequal( v.v.nsv->g, w.v.nsv->g );
        return false;
    }
    // for now, in view of need to compare non-equal types beyond those cast above, don't return this error msg
    // (that is, need to check two disparate sets, like V and E, for shared elements)
    std::cerr << "Unsupported type " << v.t << " and " << w.t << " in mtareequalgenerous\n";
    return false;
}




#endif //MATH_H
