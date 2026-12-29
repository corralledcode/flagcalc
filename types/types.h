//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_FCTYPES_H
#define FLAGCALC_FCTYPES_H
#include <map>

#include "graphs.h"

#pragma once

#define ABSCUTOFF 0.00001

class setitr;
class setitrint;
struct valms;

using VALMS_t = valms*;

using CONSTVALMS_t = const valms*;

#include <memory>
#include <utility>

#define USE_SMART_SETITR 0

using BOOL_t = uint8_t;

#if USE_SMART_SETITR
template <typename T>
using setitr_ptr_t = std::unique_ptr<T>;
#else
template <typename T>
using SETITR_ptr_t = T*;
#endif

// Convenience aliases for the two main pointer types
using SETITR_ptr    = SETITR_ptr_t<setitr>;
using SETITRINT_ptr = SETITR_ptr_t<setitrint>;


// In addition to the below macros, see bottom of setitr.h for some
// requiring complete types to be declared

#if USE_SMART_SETITR

template <typename T, typename... Args>
SETITR_ptr make_setitr(Args&&... args) {
    return std::make_unique<T>(std::forward<Args>(args)...);
}

// NOTE: below rarely used (like five times versus hundreds for the above
template <typename T, typename... Args>
SETITRINT_ptr make_setitrint(Args&&... args) {
    return std::make_unique<T>(std::forward<Args>(args)...);
}


#else

template <typename T, typename... Args>
SETITR_ptr_t<T> make_setitr(Args&&... args) {
#if USE_SMART_SETITR
    return std::make_unique<T>(std::forward<Args>(args)...);
#else
    return new T(std::forward<Args>(args)...);
#endif
}template <typename T, typename... Args>
SETITRINT_ptr make_setitrint(Args&&... args) {
    return new T(std::forward<Args>(args)...);
}
#endif


inline SETITR_ptr claim_setitr(setitr* raw) {
#if USE_SMART_SETITR
    return setitr_ptr(raw); // Wraps raw pointer in std::unique_ptr<setitr>
#else
    return raw;             // Passes raw pointer straight through
#endif
}

inline setitr* raw_setitr(const SETITR_ptr& p) noexcept {
#if USE_SMART_SETITR
    return raw_ptr(p);
#else
    return p;
#endif
}
template <typename Ptr>
auto raw_ptr(const Ptr& p) noexcept {
    if constexpr (std::is_pointer_v<Ptr>) {
        return p;
    } else {
        return p.get();
    }
}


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

struct valms
{
    measuretype t = mtbool;
    vals v{};
    SETITR_ptr seti = nullptr;
    valms* uv = nullptr;

    valms();
    ~valms();

    valms(const valms& other);
    valms& operator=(const valms& other);

    valms(valms&&) noexcept;
    valms& operator=(valms&&) noexcept;
};

inline const valms TRUE_VALMS = [] {
    valms v{};
    v.t = mtbool;
    v.v.bv = true;
    return v;
}();

inline const valms FALSE_VALMS = [] {
    valms v{};
    v.t = mtbool;
    v.v.bv = false;
    return v;
}();



// measuretype t = mtbool;
// vals v{};
// SETITR_ptr seti = nullptr;
// valms* uv = nullptr;
// };

valms to_mtbool( const valms& vin );


valms to_mtdiscrete( const valms& vin );

valms to_mtcontinuous( const valms& vin );

void mtconvertboolto( const bool vin, VALMS_t& vout );
void mtconvertdiscreteto( const int vin, VALMS_t& vout );
void mtconvertcontinuousto( const double vin, VALMS_t& vout );
void mtconvertsetto( const SETITR_ptr& vin, VALMS_t& vout );
void mtconverttupleto( const SETITR_ptr& vin, VALMS_t& vout );
void mtconvertstringto( std::string* vin, VALMS_t& vout );
void mtconvertgraphto( neighborstype* vin, VALMS_t& vout );
void mtconverttobool( const valms& vin, bool& vout );
void mtconverttodiscrete( const valms& vin, LONGINT& vout );
void mtconverttocontinuous( const valms& vin, double& vout );
void mtconverttoset( const valms& vin, SETITR_ptr& vout );

setitr* mtconverttoset_view( VALMS_t& vin, SETITR_ptr& scratch );
SETITR_ptr mtconverttoset_own(valms&& vin);

void mtconverttotuple( const valms& vin, SETITR_ptr& vout );
void mtconverttostring( const valms& vin, std::string*& vout );
void mtconverttograph( const valms& vin, neighborstype*& vout );
void mtroundtodiscrete( const valms& vin, LONGINT& vout );


void mtconverttype1( const valms& vin, valms& vout );
void mtconverttype2( const valms& vin, valms& vout );

bool mtareequal( const valms& v1, const valms& v2 );
bool mtareequalgenerous( const valms& v, const valms& w );
bool graphsequal( graphtype* g1, graphtype* g2 );







#endif //FLAGCALC_FCTYPES_H