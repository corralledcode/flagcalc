//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_FASTSETOPS_H
#define FLAGCALC_FASTSETOPS_H

// #include "../fcmath.h"

#include "setitr.h"




class abstractops
{
public:
    const std::vector<const setitr*> casts;
    public:
    virtual size_t setopcount( const size_t cutoff, const formulaoperator fo ) {std::cout << "Error: abstract empty method called (1)\n"; return -1;}
    virtual std::unique_ptr<setitr> setops( const formulaoperator fo ) {std::cerr << "Error: abstract empty method called (3)\n";
        auto out = std::make_unique<setitr>(); return out;};
    virtual bool boolsetops( const formulaoperator fo ) {return false;};
    virtual size_t setopscount( const int cutoff, const formulaoperator fo )
    {
        auto res = setops( fo );
        auto sz = res->getsize();
        switch (fo) {
        case formulaoperator::founion:
            return sz >= cutoff;
        case formulaoperator::fointersection:
            return sz < cutoff;
        default:
            return res->getsize();
        }
    }
    virtual bool iselt( const valms v )
    {
        if (casts.empty())
            return false;
        auto itr = casts[0]->getitrpos();
        while (!itr.ended()) {
            valms u = itr.getnext();
            if (mtareequal(v,u))
                return true;
        }
        return false;
    }
    abstractops( std::vector<const setitr*> castsin ) : casts(castsin) {}
    virtual ~abstractops() = default;
};

class abstractmakesubset {
protected:
    const setitr* parentset_ = nullptr;
public:
    virtual std::unique_ptr<setitr> makesubset( bool* elts ) {return nullptr;};
    virtual std::unique_ptr<setitr> makesubset( uint64_t* slice ) {return nullptr;};
    virtual size_t lookupidx( const WORKSPACEINDEX_t idxin ) {return idxin;}
    virtual int getmaxint() {std::cerr << "using abstract virtual method: error (abstractmakesubset)\n"; return 0;}
    abstractmakesubset( const setitr* parentset ) : parentset_(parentset) {}
    virtual ~abstractmakesubset() = default;
};
class abstractmakesubsegment
{
public:
    virtual std::unique_ptr<setitr> makesubsegment(const size_t start, const size_t end ) {
        std::cerr << "using abstract virtual method: error\n"; return nullptr;};
    virtual size_t getlength() {std::cerr << "using abstract virtual method: error (abstractmakesubsegment)\n"; return 0;}
};

/*
class abstractmakeinitialsegment : public abstractmakesubsegment {
public:
    std::shared_ptr<setitr> makesubsegment(const int length ) override
    {
        return this->makesubsegment(0,length);
    }
    virtual int getlength() {std::cerr << "using abstract virtual method: error\n"; return 0;}
};
*/
class abstractmakereverse
{
public:
    virtual std::unique_ptr<setitr> makereverse() {
        std::cerr << "using abstract virtual method: error\n"; return nullptr;};
    virtual size_t getlength() {std::cerr << "using abstract virtual method: error (abstractmakereverse)\n"; return 0;}
};


///////////////////////////////////////////////////////////////////////////////////////////////


abstractmakesubset* getsubsetmaker( const setitr* superset );
abstractmakesubsegment* getsubsegmentmaker( const setitr* superset );
abstractmakereverse* getreversemaker( const setitr* superset );
std::unique_ptr<abstractops> getsetops( std::vector<const setitr*> sets );
std::unique_ptr<abstractops> gettupleops( const std::vector<const setitr*> sets );
std::unique_ptr<abstractops> getsetops( const setitr* setA, const setitr* setB );
std::unique_ptr<abstractops> gettupleops( const setitr* setA, const setitr* setB );
std::unique_ptr<abstractops> getsetop( const setitr* set );

#endif //FLAGCALC_FASTSETOPS_H