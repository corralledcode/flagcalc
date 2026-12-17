//
// Created by peter on 2026-12-16.
//


#include "PluginAPI.h"
#include "meas.cpp"


inline void register_plugin(PameasContext& ctx)
{
    ctx.critFactory.registerClass<truecrit>();
    ctx.critFactory.registerClass<trianglefreecrit>();
    ctx.critFactory.registerClass<forestcrit>();
    ctx.critFactory.registerClass<treecrit>();
    ctx.critFactory.registerClass<circumferencecrit>();
    ctx.critFactory.registerClass<connectedcrit>();
    ctx.critFactory.registerClass<kconnectedcrit>();
    ctx.critFactory.registerClass<ledgeconnectedcrit>();
    ctx.critFactory.registerClass<acrit>();
    ctx.critFactory.registerClass<ecrit>();
    ctx.critFactory.registerClass<eadjcrit>();
    ctx.critFactory.registerClass<bipcrit>();
    ctx.critFactory.registerClass<Nsscrit>();
    ctx.critFactory.registerClass<Separatescrit>();
    ctx.critFactory.registerClass<connvscrit>();
    ctx.critFactory.registerClass<connvcrit>();
    ctx.critFactory.registerClass<connvscrit>();
    ctx.critFactory.registerClass<indnpcrit>();
    ctx.critFactory.registerClass<nwisecrit>();
    ctx.critFactory.registerClass<toBoolcrit>();
    ctx.critFactory.registerClass<embedsinducedcrit>();
    ctx.critFactory.registerClass<connvusingsetcrit>();
    ctx.critFactory.registerClass<embedscrit>();
    ctx.critFactory.registerClass<hastopologicalminorcrit>();
    ctx.critFactory.registerClass<hastopologicalminor4crit>();
    ctx.critFactory.registerClass<hasminorcrit>();
    ctx.critFactory.registerClass<knpcrit>();
    ctx.critFactory.registerClass<radiuscrit>();
    ctx.critFactory.registerClass<diametercrit>();
    ctx.critFactory.registerClass<connected1crit>();
    ctx.critFactory.registerClass<connvsscrit>();


/*
    auto (fc) = critfactory<forestcrit>;
    auto (tc) = critfactory<treecrit>;
    auto (kn) = critfactory<knpcrit>;
    auto (connc) = critfactory<connectedcrit>;
    auto (radiusc) = critfactory<radiuscrit>;
    auto (circc) = critfactory<circumferencecrit>;
    auto (diamc) = critfactory<diametercrit>;
    auto (conn1c) = critfactory<connected1crit>;
    auto (kconnc) = critfactory<kconnectedcrit>;
    auto (ledgeconnc) = critfactory<ledgeconnectedcrit>;
    auto (ac) = critfactory<acrit>;
    auto (ec) = critfactory<ecrit>;
    auto (eadjc) = critfactory<eadjcrit>;
    auto (bipc) = critfactory<bipcrit>;
    auto (Nssc) = critfactory<Nsscrit>;
    auto (Separatesc) = critfactory<Separatescrit>;
    auto (connvssc) = critfactory<connvsscrit>;
    auto (connvc) = critfactory<connvcrit>;
    auto (connvsc) = critfactory<connvscrit>;
    auto (indnpc) = critfactory<indnpcrit>;
    auto (nwisec) = critfactory<nwisecrit>;
    auto (toBoolc) = critfactory<toBoolcrit>;
    auto (embedsinducedc) = critfactory<embedsinducedcrit>;
    auto (connvusingsetc) = critfactory<connvusingsetcrit>;
    auto (embedsc) = critfactory<embedscrit>;
    auto (hastopologicalminorc) = critfactory<hastopologicalminorcrit>;
    auto (hastopologicalminorc4) = critfactory<hastopologicalminor4crit>;
    auto (hasminorc) = critfactory<hasminorcrit>;
    auto (connvusingedgesc) = critfactory<connvusingedgescrit>;

    crsfactory.push_back(c1); // truecrit
    crsfactory.push_back(cr1);
    crsfactory.push_back(fc);
    crsfactory.push_back(tc);
    crsfactory.push_back(kn);
    crsfactory.push_back(connc);
    crsfactory.push_back(radiusc);
    crsfactory.push_back(circc);
    crsfactory.push_back(diamc);
    crsfactory.push_back(conn1c);
    crsfactory.push_back(kconnc);
    crsfactory.push_back(ledgeconnc);
    crsfactory.push_back(ac);
    crsfactory.push_back(ec);
    crsfactory.push_back(eadjc);
    crsfactory.push_back(bipc);
    crsfactory.push_back(Nssc);
    crsfactory.push_back(Separatesc);
    crsfactory.push_back(connvssc);
    crsfactory.push_back(connvc);
    crsfactory.push_back(connvsc);
    crsfactory.push_back(indnpc);
    crsfactory.push_back(nwisec);
    crsfactory.push_back(toBoolc);
    crsfactory.push_back(embedsinducedc);
    crsfactory.push_back(connvusingsetc);
    crsfactory.push_back(connvusingedgesc);
    crsfactory.push_back(embedsc);
    crsfactory.push_back(hastopologicalminorc);
    crsfactory.push_back(hastopologicalminorc4);
    crsfactory.push_back(hasminorc);

    // ...


    for (int n = 0; n < crsfactory.size(); ++n) {
        crs.push_back((*crsfactory[n])(&rec));
    }
*/

    ctx.measFactory.registerClass<avgdegreemeas>();
    ctx.measFactory.registerClass<legacygirthmeas>();
    ctx.measFactory.registerClass<connectedmeas>();
    ctx.measFactory.registerClass<radiusmeas>();
    ctx.measFactory.registerClass<circumferencemeas>();
    ctx.measFactory.registerClass<legacycircumferencemeas>();
    ctx.measFactory.registerClass<diametermeas>();
    ctx.measFactory.registerClass<girthmeas>();
    ctx.measFactory.registerClass<toRealmeas>();
    ctx.measFactory.registerClass<Lovaszthetameas>();

/*

    // add any new measure types to the list here...

    auto (ms4) = measfactory<avgdegreemeas>;
    auto (ms7) = measfactory<legacygirthmeas>;
    auto (mc) = measfactory<maxcliquemeas>;
    auto (cnm) = measfactory<connectedmeas>;
    auto (rm) = measfactory<radiusmeas>;
    auto (circm) = measfactory<circumferencemeas>;
    auto (lcircm) = measfactory<legacycircumferencemeas>;
    auto (diamm) = measfactory<diametermeas>;
    auto (gm) = measfactory<girthmeas>;
    auto (toRealm) = measfactory<toRealmeas>;
    auto (Lovaszthetam) = measfactory<Lovaszthetameas>;

    mssfactory.push_back(ms4);
    mssfactory.push_back(ms7);
    mssfactory.push_back(mc);
    mssfactory.push_back(cnm);
    mssfactory.push_back(rm);
    mssfactory.push_back(circm);
    mssfactory.push_back(lcircm);
    mssfactory.push_back(diamm);
    mssfactory.push_back(gm);
    mssfactory.push_back(toRealm);
    mssfactory.push_back(Lovaszthetam);

    // ,,,

    for (int n = 0; n < mssfactory.size(); ++n) {
        mss.push_back((*mssfactory[n])(&rec));
    }

*/

    ctx.tallyFactory.registerClass<dimtally>();
    ctx.tallyFactory.registerClass<edgecnttally>();
    ctx.tallyFactory.registerClass<mindegreetally>();
    ctx.tallyFactory.registerClass<maxdegreetally>();
    ctx.tallyFactory.registerClass<Kntally>();
    ctx.tallyFactory.registerClass<indntally>();
    ctx.tallyFactory.registerClass<ncycletally>();
    ctx.tallyFactory.registerClass<kappatally>();
    ctx.tallyFactory.registerClass<lambdatally>();
    ctx.tallyFactory.registerClass<vdtally>();
    ctx.tallyFactory.registerClass<sizetally>();
    ctx.tallyFactory.registerClass<lengthtally>();
    ctx.tallyFactory.registerClass<pctally>();
    ctx.tallyFactory.registerClass<idxtally>();
    ctx.tallyFactory.registerClass<Ntally>();
    ctx.tallyFactory.registerClass<cyclesvtally>();
    ctx.tallyFactory.registerClass<Chitally>();
    ctx.tallyFactory.registerClass<Chigreedytally>();
    ctx.tallyFactory.registerClass<Chiprimetally>();
    ctx.tallyFactory.registerClass<Chiprimegreedytally>();
    ctx.tallyFactory.registerClass<Nsstally>();
    ctx.tallyFactory.registerClass<cyclestally>();
    ctx.tallyFactory.registerClass<toInttally>();
    ctx.tallyFactory.registerClass<conntally>();
    ctx.tallyFactory.registerClass<embedsinducedtally>();
    ctx.tallyFactory.registerClass<embedstally>();
    ctx.tallyFactory.registerClass<randomtally>();
    ctx.tallyFactory.registerClass<roundtally>();
    ctx.tallyFactory.registerClass<maxcliquetally>();
    ctx.tallyFactory.registerClass<maxindtally>();


    /*
    // add any new tally types to the list here...

    auto (ms2) = tallyfactory<dimtally>;
    auto (ms3) = tallyfactory<edgecnttally>;
    auto (ms5) = tallyfactory<mindegreetally>;
    auto (ms6) = tallyfactory<maxdegreetally>;
    auto (Knt) = tallyfactory<Kntally>;
    auto (indnt) = tallyfactory<indntally>;
    auto (ncyclet) = tallyfactory<ncycletally>;
    auto (kappat) = tallyfactory<kappatally>;
    auto (lambdat) = tallyfactory<lambdatally>;
    auto (vdt) = tallyfactory<vdtally>;
    auto (st) = tallyfactory<sizetally>;
    auto (lt) = tallyfactory<lengthtally>;
    auto (pct) = tallyfactory<pctally>;
    auto (idxt) = tallyfactory<idxtally>;
    auto (Nt) = tallyfactory<Ntally>;
    auto (cyclesvt) = tallyfactory<cyclesvtally>;
    auto (Chit) = tallyfactory<Chitally>;
    auto (Chigreedyt) = tallyfactory<Chigreedytally>;
    auto (Chiprimet) = tallyfactory<Chiprimetally>;
    auto (Chiprimegreedyt) = tallyfactory<Chiprimegreedytally>;
    auto (Nsst) = tallyfactory<Nsstally>;
    auto (cyclest) = tallyfactory<cyclestally>;
    auto (toIntt) = tallyfactory<toInttally>;
    auto (connt) = tallyfactory<conntally>;
    auto (embedsinducedt) = tallyfactory<embedsinducedtally>;
    auto (embedst) = tallyfactory<embedstally>;
    auto (randomt) = tallyfactory<randomtally>;
    auto (roundt) = tallyfactory<roundtally>;

    tysfactory.push_back(ms2);
    tysfactory.push_back(ms3);
    tysfactory.push_back(ms5);
    tysfactory.push_back(ms6);
    tysfactory.push_back(Knt);
    tysfactory.push_back(indnt);
    tysfactory.push_back(ncyclet);
    tysfactory.push_back(kappat);
    tysfactory.push_back(lambdat);
    tysfactory.push_back(vdt);
    tysfactory.push_back(st);
    tysfactory.push_back(lt);
    tysfactory.push_back(pct);
    tysfactory.push_back(idxt);
    tysfactory.push_back(Nt);
    tysfactory.push_back(cyclesvt);
    tysfactory.push_back(Chit);
    tysfactory.push_back(Chigreedyt);
    tysfactory.push_back(Chiprimet);
    tysfactory.push_back(Chiprimegreedyt);
    tysfactory.push_back(Nsst);
    tysfactory.push_back(cyclest);
    tysfactory.push_back(toIntt);
    tysfactory.push_back(connt);
    tysfactory.push_back(embedsinducedt);
    tysfactory.push_back(embedst);
    tysfactory.push_back(randomt);
    tysfactory.push_back(roundt);

    // ...

    for (int n = 0; n < tysfactory.size(); ++n) {
        tys.push_back((*tysfactory[n])(&rec));
    }
    */

    ctx.setFactory.registerClass<Vset>();
    ctx.setFactory.registerClass<Pset>();
    ctx.setFactory.registerClass<Sizedsubset>();
    ctx.setFactory.registerClass<NNset>();
    ctx.setFactory.registerClass<Nullset>();
    ctx.setFactory.registerClass<Eset>();
    ctx.setFactory.registerClass<idxset>();
    ctx.setFactory.registerClass<TupletoSet>();
    ctx.setFactory.registerClass<Pathsset>();
    ctx.setFactory.registerClass<Pathsusingvsetset>();
    ctx.setFactory.registerClass<Pathsusingesetset>();
    ctx.setFactory.registerClass<Cyclesvset>();
    ctx.setFactory.registerClass<Setpartitionset>();
    ctx.setFactory.registerClass<nEset>();
    ctx.setFactory.registerClass<Cyclesset>();
    ctx.setFactory.registerClass<Permset>();
    ctx.setFactory.registerClass<Subgraphsset>();
    ctx.setFactory.registerClass<InducedSubgraphsset>();
    ctx.setFactory.registerClass<Componentsset>();
    ctx.setFactory.registerClass<Edgesset>();
    ctx.setFactory.registerClass<Automset>();
    ctx.setFactory.registerClass<Connc>();
    ctx.setFactory.registerClass<Nset>();
    ctx.setFactory.registerClass<Choiceset>();
    ctx.setFactory.registerClass<Choice2set>();
    ctx.setFactory.registerClass<aset>();
    ctx.setFactory.registerClass<eadjset>();
    ctx.setFactory.registerClass<e2eadjset>();
    ctx.setFactory.registerClass<Epathsset>();
    ctx.setFactory.registerClass<Mapsset>();
    ctx.setFactory.registerClass<Gpathsset>();
    ctx.setFactory.registerClass<nWalksvset>();
    ctx.setFactory.registerClass<Setnpartitionset>();
#ifdef FLAGCALC_CUDA
    ctx.setFactory.registerClass<CUDAConnset>();
#endif

    /*
    
    auto (Vs) = setfactory<Vset>;
    auto (Ps) = setfactory<Pset>;
    auto (Sizedsubs) = setfactory<Sizedsubset>;
    auto (NNs) = setfactory<NNset>;
    auto (Nulls) = setfactory<Nullset>;
    auto (Es) = setfactory<Eset>;
    auto (idxs) = setfactory<idxset>;
    auto (TtoS) = setfactory<TupletoSet>;
    auto (Paths) = setfactory<Pathsset>;
    auto (Pathsusingvsets) = setfactory<Pathsusingvsetset>;
    auto (Pathsusingesets) = setfactory<Pathsusingesetset>;
    auto (Cyclesvs) = setfactory<Cyclesvset>;
    auto (Setpartitions) = setfactory<Setpartitionset>;
    auto (nEs) = setfactory<nEset>;
    auto (Cycless) = setfactory<Cyclesset>;
    auto (Perms) = setfactory<Permset>;
    auto (Subgraphss) = setfactory<Subgraphsset>;
    auto (InducedSubgraphss) = setfactory<InducedSubgraphsset>;
    auto (Componentss) = setfactory<Componentsset>;
    auto (Edgess) = setfactory<Edgesset>;
    auto (Automs) = setfactory<Automset>;
    auto (Conncs) = setfactory<Connc>;
    auto (Ns) = setfactory<Nset>;
    auto (Choices) = setfactory<Choiceset>;
    auto (Choice2s) = setfactory<Choice2set>;
    auto (as) = setfactory<aset>;
    auto (eadjs) = setfactory<eadjset>;
    auto (e2eadjs) = setfactory<e2eadjset>;
    auto (Epathss) = setfactory<Epathsset>;
    auto (Mapss) = setfactory<Mapsset>;
    auto (Gpathss) = setfactory<Gpathsset>;
#ifdef FLAGCALC_CUDA
    auto (CUDAConncs) = setfactory<CUDAConnset>;
#endif
    auto (nWalksvs) = setfactory<nWalksvset>;
    auto (Setnpartitions) = setfactory<Setnpartitionset>;

    stsfactory.push_back(Vs);
    stsfactory.push_back(Ps);
    stsfactory.push_back(Sizedsubs);
    stsfactory.push_back(NNs);
    stsfactory.push_back(Nulls);
    stsfactory.push_back(Es);
    stsfactory.push_back(idxs);
    stsfactory.push_back(TtoS);
    stsfactory.push_back(Paths);
    stsfactory.push_back(Cyclesvs);
    stsfactory.push_back(Setpartitions);
    stsfactory.push_back(Setnpartitions);
    stsfactory.push_back(nEs);
    stsfactory.push_back(Cycless);
    stsfactory.push_back(Perms);
    // stsfactory.push_back(Subgraphss);
    // stsfactory.push_back(InducedSubgraphss);
    stsfactory.push_back(Componentss);
    stsfactory.push_back(Edgess);
    stsfactory.push_back(Automs);
    stsfactory.push_back(Conncs);
    stsfactory.push_back(Ns);
    stsfactory.push_back(Choices);
    stsfactory.push_back(Choice2s);
    stsfactory.push_back(as);
    stsfactory.push_back(eadjs);
    stsfactory.push_back(e2eadjs);
    stsfactory.push_back(Epathss);
    stsfactory.push_back(Pathsusingvsets);
    stsfactory.push_back(Pathsusingesets);
    stsfactory.push_back(Mapss);
    stsfactory.push_back(Gpathss);
#ifdef FLAGCALC_CUDA
    stsfactory.push_back(CUDAConncs);
#endif
    stsfactory.push_back(nWalksvs);

    for (int n = 0; n < stsfactory.size(); ++n) {
        sts.push_back((*stsfactory[n])(&rec));
    }
*/
    // ...

    ctx.tupleFactory.registerClass<Chituple>();
    ctx.tupleFactory.registerClass<Chigreedytuple>();
    ctx.tupleFactory.registerClass<Stuple>();
    ctx.tupleFactory.registerClass<nwalksbetweentuple>();
    ctx.tupleFactory.registerClass<Connvtuple>();
    ctx.tupleFactory.registerClass<Connmatrix>();
    ctx.tupleFactory.registerClass<Subtuple>();
    ctx.tupleFactory.registerClass<Pathtuple>();
    ctx.tupleFactory.registerClass<Reversetuple>();
    ctx.tupleFactory.registerClass<Tallytuple>();
    ctx.tupleFactory.registerClass<Flattentuple>();
#ifdef FLAGCALC_CUDA
    ctx.tupleFactory.registerClass<>();
    ctx.tupleFactory.registerClass<>();
#endif



    /*

    auto (Chip) = tuplefactory<Chituple>;
    auto (Chigreedyp) = tuplefactory<Chigreedytuple>;
    auto (Sp) = tuplefactory<Stuple>;
    auto (nwalksbetweenp) = tuplefactory<nwalksbetweentuple>;
    auto (Connvp) = tuplefactory<Connvtuple>;
    auto (Connmatrixp) = tuplefactory<Connmatrix>;
    auto (Subp) = tuplefactory<Subtuple>;
#ifdef FLAGCALC_CUDA
    auto (CUDAnwalksbetweenp) = tuplefactory<CUDAnwalksbetweentuple>;
    auto (CUDAConnvp) = tuplefactory<CUDAConnvtuple>;
#endif
    auto (Pathp) = tuplefactory<Pathtuple>;
    auto (Reversep) = tuplefactory<Reversetuple>;
    auto (Tallyp) = tuplefactory<Tallytuple>;
    auto (Flattenp) = tuplefactory<Flattentuple>;

    ossfactory.push_back(Chip);
    ossfactory.push_back(Chigreedyp);
    ossfactory.push_back(Sp);
    ossfactory.push_back(nwalksbetweenp);
    ossfactory.push_back(Connvp);
    ossfactory.push_back(Connmatrixp);
    ossfactory.push_back(Subp);
#ifdef FLAGCALC_CUDA
    ossfactory.push_back(CUDAnwalksbetweenp);
    ossfactory.push_back(CUDAConnvp);
#endif
    ossfactory.push_back(Pathp);
    ossfactory.push_back(Reversep);
    ossfactory.push_back(Tallyp);
    ossfactory.push_back(Flattenp);

    for (int n = 0; n < ossfactory.size(); ++n) {
        oss.push_back((*ossfactory[n])(&rec));
    }

    // auto (Gg) = stringfactory<Ggmeas>;

    // rmsfactory.push_back(Chip);

    // for (int n = 0; n < rmsfactory.size(); ++n) {
    //    oss.push_back((*rmsfactory[n])(&rec));
    // }
*/

    ctx.graphFactory.registerClass<GraphonVEgmeas>();
    ctx.graphFactory.registerClass<SubgraphonUgmeas>();
    ctx.graphFactory.registerClass<Ggmeas>();
    ctx.graphFactory.registerClass<Complementgmeas>();
    ctx.graphFactory.registerClass<Closuregmeas>();
    ctx.graphFactory.registerClass<SubgraphonVEgmeas>();
    ctx.graphFactory.registerClass<Kgmeas>();
    ctx.graphFactory.registerClass<Igmeas>();
    ctx.graphFactory.registerClass<Cgmeas>();
    ctx.graphFactory.registerClass<pPartitegmeas>();
    ctx.graphFactory.registerClass<Contractiongmeas>();

    /*
    auto (GraphonVEg) = graphfactory<GraphonVEgmeas>;
    auto (SubgraphonUg) = graphfactory<SubgraphonUgmeas>;
    auto (Gg) = graphfactory<Ggmeas>;
    auto (Complementg) = graphfactory<Complementgmeas>;
    auto (Closureg) = graphfactory<Closuregmeas>;
    auto (SubgraphonVEg) = graphfactory<SubgraphonVEgmeas>;
    auto (Kg) = graphfactory<Kgmeas>;
    auto (Ig) = graphfactory<Igmeas>;
    auto (Cg) = graphfactory<Cgmeas>;
    auto (SPartiteg) = graphfactory<pPartitegmeas>;
    auto (Contractiong) = graphfactory<Contractiongmeas>;

    gmsfactory.push_back(GraphonVEg);
    gmsfactory.push_back(SubgraphonUg);
    gmsfactory.push_back(Gg);
    gmsfactory.push_back(Complementg);
    gmsfactory.push_back(Closureg);
    gmsfactory.push_back(SubgraphonVEg);
    gmsfactory.push_back(Kg);
    gmsfactory.push_back(Ig);
    gmsfactory.push_back(Cg);
    gmsfactory.push_back(SPartiteg);
    gmsfactory.push_back(Contractiong);

    for (int n = 0; n < gmsfactory.size(); ++n) {
        gms.push_back((*gmsfactory[n])(&rec));
    }
    */
}
