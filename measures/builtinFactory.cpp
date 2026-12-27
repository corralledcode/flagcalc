//
// Created by peter on 2026-12-16.
//


#include "PluginAPI.h"
// #include "meas.cpp"
// #include "cudameas.cu"
#include "builtinFactory.h"
#include "meas_sentential.h"
#include "meas.h"
#include "meas_nonsets.h"
#include "meas_sets0.h"
#ifndef FLAGCALC_SANDBOX
#include "meas_sets1.h"
#include "meas_sets2.h"
#include "meas_graphs.h"
#endif



PLUGIN_EXPORT void register_plugin(const FactoryMap& factories) {
    // Look up whichever factory the plugin needs by measuretype:
    if (auto it = factories.find(measuretype::mtbool); it != factories.end())
    {
        auto* fac = static_cast<CritFactory*>(it->second);
        fac->registerClass<truecrit>();
        fac->registerClass<trianglefreecrit>();
        fac->registerClass<forestcrit>();
        fac->registerClass<treecrit>();
        fac->registerClass<circumferencecrit>();
        fac->registerClass<connectedcrit>();
        fac->registerClass<kconnectedcrit>();
        fac->registerClass<ledgeconnectedcrit>();
        fac->registerClass<acrit>();
        fac->registerClass<ecrit>();
        fac->registerClass<eadjcrit>();
        fac->registerClass<bipcrit>();
        fac->registerClass<Nsscrit>();
        fac->registerClass<Separatescrit>();
        fac->registerClass<connvscrit>();
        fac->registerClass<connvcrit>();
        fac->registerClass<connvscrit>();
        fac->registerClass<indnpcrit>();
        fac->registerClass<nwisecrit>();
        fac->registerClass<toBoolcrit>();
        fac->registerClass<embedsinducedcrit>();
        fac->registerClass<connvusingsetcrit>();
        fac->registerClass<embedscrit>();
        fac->registerClass<hastopologicalminorcrit>();
        fac->registerClass<hastopologicalminor4crit>();
        fac->registerClass<hasminorcrit>();
        fac->registerClass<knpcrit>();
        fac->registerClass<radiuscrit>();
        fac->registerClass<diametercrit>();
        fac->registerClass<connected1crit>();
        fac->registerClass<connvsscrit>();
    
    
    
    
    }
    if (auto it = factories.find(measuretype::mtdiscrete); it != factories.end())
    {
        auto* fac = static_cast<TallyFactory*>(it->second);
        fac->registerClass<dimtally>();
        fac->registerClass<edgecnttally>();
        fac->registerClass<mindegreetally>();
        fac->registerClass<maxdegreetally>();
        fac->registerClass<Kntally>();
        fac->registerClass<indntally>();
        fac->registerClass<ncycletally>();
        fac->registerClass<kappatally>();
        fac->registerClass<lambdatally>();
        fac->registerClass<vdtally>();
        fac->registerClass<sizetally>();
        fac->registerClass<lengthtally>();
        fac->registerClass<pctally>();
        fac->registerClass<idxtally>();
        fac->registerClass<Ntally>();
        fac->registerClass<cyclesvtally>();
        fac->registerClass<Chitally>();
        fac->registerClass<Chigreedytally>();
        fac->registerClass<Chiprimetally>();
        fac->registerClass<Chiprimegreedytally>();
        fac->registerClass<Nsstally>();
        fac->registerClass<cyclestally>();
        fac->registerClass<toInttally>();
        fac->registerClass<conntally>();
        fac->registerClass<embedsinducedtally>();
        fac->registerClass<embedstally>();
        fac->registerClass<randomtally>();
        fac->registerClass<roundtally>();
        fac->registerClass<maxcliquetally>();
        fac->registerClass<maxindtally>();
    
    
    
    }
    if (auto it = factories.find(measuretype::mtcontinuous); it != factories.end())
    {
        auto* fac = static_cast<MeasFactory*>(it->second);
        fac->registerClass<avgdegreemeas>();
        fac->registerClass<legacygirthmeas>();
        fac->registerClass<connectedmeas>();
        fac->registerClass<radiusmeas>();
        fac->registerClass<circumferencemeas>();
        fac->registerClass<legacycircumferencemeas>();
        fac->registerClass<diametermeas>();
        fac->registerClass<girthmeas>();
        fac->registerClass<toRealmeas>();
        fac->registerClass<Lovaszthetameas>();
    }

#ifdef FLAGCALC_SANDBOX
    // then only register a couple sets

        if (auto it = factories.find(measuretype::mtset); it != factories.end())
    {
        auto* fac = static_cast<SetFactory*>(it->second);
        fac->registerClass<Vset>();
        fac->registerClass<Pset>();
        fac->registerClass<Eset>();
        fac->registerClass<idxset>();

    }
    if (auto it = factories.find(measuretype::mttuple); it != factories.end())
    {
        auto* fac = static_cast<TupleFactory*>(it->second);
    }



#else

    if (auto it = factories.find(measuretype::mtset); it != factories.end())
    {
        auto* fac = static_cast<SetFactory*>(it->second);
        fac->registerClass<Vset>();
        fac->registerClass<Pset>();
        fac->registerClass<Sizedsubset>();
        fac->registerClass<NNset>();
        fac->registerClass<Nullset>();
        fac->registerClass<Eset>();
        fac->registerClass<idxset>();
        fac->registerClass<TupletoSet>();
        fac->registerClass<Pathsset>();
        fac->registerClass<Pathsusingvsetset>();
        fac->registerClass<Pathsusingesetset>();
        fac->registerClass<Cyclesvset>();
        fac->registerClass<Setpartitionset>();
        fac->registerClass<nEset>();
        fac->registerClass<Cyclesset>();
        fac->registerClass<Permset>();
        fac->registerClass<Subgraphsset>();
        fac->registerClass<InducedSubgraphsset>();
        fac->registerClass<Componentsset>();
        fac->registerClass<Edgesset>();
        fac->registerClass<Automset>();
        fac->registerClass<Connc>();
        fac->registerClass<Nset>();
        fac->registerClass<Choiceset>();
        fac->registerClass<Choice2set>();
        fac->registerClass<aset>();
        fac->registerClass<eadjset>();
        fac->registerClass<e2eadjset>();
        fac->registerClass<Epathsset>();
        fac->registerClass<Mapsset>();
        fac->registerClass<Gpathsset>();
        fac->registerClass<nWalksvset>();
        fac->registerClass<Setnpartitionset>();
#ifdef FLAGCALC_CUDA
#endif
    
    
    
    }
    if (auto it = factories.find(measuretype::mttuple); it != factories.end())
    {
        auto* fac = static_cast<TupleFactory*>(it->second);
        fac->registerClass<Chituple>();
        fac->registerClass<Chigreedytuple>();
        fac->registerClass<Stuple>();
        fac->registerClass<nwalksbetweentuple>();
        fac->registerClass<Connvtuple>();
        fac->registerClass<Connmatrix>();
        fac->registerClass<Subtuple>();
        fac->registerClass<Pathtuple>();
        fac->registerClass<Reversetuple>();
        fac->registerClass<Tallytuple>();
        fac->registerClass<Flattentuple>();
#ifdef FLAGCALC_CUDA
#endif

    
    
    }

#endif
    if (auto it = factories.find(measuretype::mtstring); it != factories.end())
    {
        auto* fac = static_cast<StringFactory*>(it->second);

    
    
    
    }


#ifdef FLAGCALC_SANDBOX
    if (auto it = factories.find(measuretype::mtgraph); it != factories.end())
    {
        auto* fac = static_cast<GraphFactory*>(it->second);

    }

#else


    if (auto it = factories.find(measuretype::mtgraph); it != factories.end())
    {
        auto* fac = static_cast<GraphFactory*>(it->second);
        fac->registerClass<GraphonVEgmeas>();
        fac->registerClass<SubgraphonUgmeas>();
        fac->registerClass<Ggmeas>();
        fac->registerClass<Complementgmeas>();
        fac->registerClass<Closuregmeas>();
        fac->registerClass<SubgraphonVEgmeas>();
        fac->registerClass<Kgmeas>();
        fac->registerClass<Igmeas>();
        fac->registerClass<Cgmeas>();
        fac->registerClass<pPartitegmeas>();
        fac->registerClass<Contractiongmeas>();

    }

#endif




    if (auto it = factories.find(measuretype::mtuncast); it != factories.end()) {
        auto* setFac = static_cast<UncastFactory*>(it->second);

    }












}

