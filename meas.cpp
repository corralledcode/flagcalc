//
// Created by peterglenn on 7/16/24.
//

#include "evaluate/eval_records.h"
#include "types/graphs.h"
#include <unordered_set>
#include <random>

// #include "cudagraph.cuh"
// #include "cudaengine.cuh"
#include <ranges>
#include <vector>

#include "measures/sdp.h"

/*
template<typename T> crit* critfactory(mrecords* recin) {return new T(recin);}
template<typename T> meas* measfactory(mrecords* recin) {return new T(recin);}
template<typename T> tally* tallyfactory(mrecords* recin) {return new T(recin);}
template<typename T> set* setfactory(mrecords* recin) {return new T(recin);}
template<typename T> set* tuplefactory(mrecords* recin) {return new T(recin);}
template<typename T> strmeas* stringfactory(mrecords* recin) {return new T(recin);}
template<typename T> gmeas* graphfactory(mrecords* recin) {return new T(recin);}
*/


#ifdef FLAGCALC_CUDA

void evalmformula::childCUDAspawnwithcriterion(formulaclass& fc, namedparams& context, bool* &crit, CUDAvalms* &out, unsigned int& sz,const THREADINDEX_t threadnumber)
{

#ifdef CUDADEBUG2
    auto starttime = std::chrono::high_resolution_clock::now();
#endif


    CUDAdataspaces Cdss {};
    CUDAdataspaces CdssNEW {};
    Cdss.g = this->ns->g;
    Cdss.ns = this->ns;

    CUDAextendedcontext modelCec {};
    quantifiermanager qm(this,fc,context,threadnumber);

    if (qm.checkGPUquantforfast(fc, modelCec.numfastn, sz))
    {
        flattenformulaclassforCUDA(fc.fcright, Cdss);
        flattencontextforCUDA(context,0,nullptr,Cdss);
        Cdss.populateCUDAec(modelCec);
        out = new CUDAvalms[sz];
        crit = new bool[sz];
        CUDAevalwithcriterionfast( crit, out, modelCec, modelCec.fctop, this->ns->g->dim, sz );
        return;
    }

    flattenformulaclassforCUDA(fc.fcright, Cdss);

    flattencontextforCUDA(context,0,nullptr,Cdss);

    int oldcontextsize = context.size();

    qm.prepwork();

    bool first = true;
    std::vector<CUDAextendedcontext> Cecv {};
    Cdss.copyCUDAdataspaces(CdssNEW);
    while (!qm.ended())
    {
        CUDAextendedcontext Cec;

        flattencontextforCUDA(context,oldcontextsize,&Cdss,CdssNEW );

        if (first)
        {
            CUDAprognosticatespaceneeded(CdssNEW,CdssNEW.fctop);
            CdssNEW.populateCUDAec( modelCec );
            first = false;
        }
        Cec = modelCec;
        Cec.CUDAvalsarraysize = 0; // essential to avoid error
        Cec.CUDAcontextsize = 0;
        Cec.namedvararraysize = 0;
        CdssNEW.populateCUDAecvolatileonly(Cec);
        Cecv.push_back(Cec);
        qm.multipleadvance();
    }
    qm.cleanup();

    CUDAextendedcontext* Cecs = new CUDAextendedcontext[Cecv.size()];
    int l = 0;
    for (auto Ce : Cecv)
        Cecs[l++] = Ce;

#ifdef CUDADEBUG2
    auto stoptime = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stoptime - starttime);

    std::cout << "CUDA flattening and prep: " << duration.count() << " microseconds" << std::endl;
#endif

    sz = Cecv.size();
    out = new CUDAvalms[sz];
    crit = new bool[sz];
    if (sz > 0)
        CUDAevalwithcriterion( crit, out, Cecs, Cecs[0].fctop, sz );

    for (auto Ce : Cecv)
    {
        // delete[] Ce.CUDAvalsarray;
        // delete[] Ce.CUDAliteralarray;
        // delete[] Ce.CUDAfcarray;
        delete[] Ce.CUDAcontext;
        // delete[] Ce.namedvararray;
    }
    delete[] Cecs;
}
#endif


