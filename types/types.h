//
// Created by peter on 2026-12-25.
//

#ifndef FLAGCALC_FCTYPES_H
#define FLAGCALC_FCTYPES_H
#include <map>

#include "graphs.h"

#define ABSCUTOFF 0.00001

class setitr;
class setitrint;

using SETITR_t = std::unique_ptr<setitr>;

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
    SETITR_t seti = nullptr;
    valms* uv = nullptr;

    valms();
    ~valms();

    valms(const valms& other);
    valms& operator=(const valms& other);

    valms(valms&&) noexcept;
    valms& operator=(valms&&) noexcept;
};


// measuretype t = mtbool;
// vals v{};
// std::unique_ptr<setitr> seti = nullptr;
// valms* uv = nullptr;
// };

valms to_mtbool( const valms v );


valms to_mtdiscrete( const valms v );

valms to_mtcontinuous( const valms v );

void mtconvertboolto( const bool vin, valms& vout );
void mtconvertdiscreteto( const int vin, valms& vout );
void mtconvertcontinuousto( const double vin, valms& vout );
void mtconvertsetto( const std::unique_ptr<setitr>& vin, valms& vout );
void mtconverttupleto( const std::unique_ptr<setitr>& vin, valms& vout );
void mtconvertstringto( std::string* vin, valms& vout );
void mtconvertgraphto( neighborstype* vin, valms& vout );
void mtconverttobool( const valms& vin, bool& vout );
void mtconverttodiscrete( const valms& vin, LONGINT& vout );
void mtconverttocontinuous( const valms& vin, double& vout );
void mtconverttoset( valms& vin, std::unique_ptr<setitr>& vout );

setitr* mtconverttoset_view( valms& vin, std::unique_ptr<setitr>& scratch );
std::unique_ptr<setitr> mtconverttoset_own(valms&& vin);

void mtconverttotuple( const valms& vin, std::unique_ptr<setitr>& vout );
void mtconverttostring( const valms& vin, std::string*& vout );
void mtconverttograph( const valms& vin, neighborstype*& vout );
void mtroundtodiscrete( const valms& vin, LONGINT& vout );


void mtconverttype1( const valms& vin, valms& vout );
void mtconverttype2( const valms& vin, valms& vout );

bool mtareequal( const valms& v1, const valms& v2 );
bool mtareequalgenerous( const valms& v, valms& w );
bool graphsequal( graphtype* g1, graphtype* g2 );




#endif //FLAGCALC_FCTYPES_H