//
// Created by peter on 2026-12-28.
//
#include "eval_quantifiers_factory.h"
#include "eval_records.h"

template <bool HasCriterion>
const valms* eval_exists_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    while (!qm.ended()) {
        if constexpr (HasCriterion) {
            const valms* crit_val = emf.evalinternal(*qm.criterion, context, threadnumber);
            if (!crit_val || !to_mtbool(*crit_val).v.bv)
            {
                qm.multipleadvance();
                continue;
            }
            const valms* rhs = emf.evalinternal(*fc.fcright, context, threadnumber);
            if (rhs && to_mtbool(*rhs).v.bv) {
                return &TRUE_VALMS;
            }
        }
        qm.multipleadvance();
    }
    return &FALSE_VALMS;
}


template <bool HasCriterion>
const valms* eval_set_cpu_crit(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    size_t i = 0;
    setitrsubset* subset = nullptr;

    if constexpr (!HasCriterion)
    {
        if (qm.supersetpos.size() > 1)
            std::cerr << "supersetpos.size() > 1 not implemented yet" << std::endl;
        subset = make_setitr<setitrsubset>(qm.supersetpos[0].parent);
    }
    std::vector<const valms*> tot {};
    while (!qm.ended())
    {
        if constexpr (!HasCriterion)
        {
            const valms* c = emf.evalinternal(*fc.fcright, context,threadnumber);
            if (c->v.bv)
            {
                subset->set(i);
            }
            i++;

        } else
        {
            const valms* c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (c->v.bv)
            {
                auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
                bool match = false;
                for (VERTEX_t i = 0; !match && i < tot.size(); i++)
                    match = match || mtareequal(*tot[i], *v);
                if (!match) {
                    // claimset(v);
                    tot.push_back(v);
                }
            }
        }
        qm.multipleadvance();
    }
    valms& newres = emf.alloc_valms(mtset);
    if constexpr (HasCriterion)
        idealizeset(tot,newres);
    else
    {
        subset->invalidate();
        newres.seti = subset;
    }
    return &newres;
}

namespace {
    const bool reg_exists_cpu_both =
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexists, StorageMode::CPU, FilterMode::None},
            &eval_exists_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexists, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_exists_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqset, StorageMode::CPU, FilterMode::None},
            &eval_set_cpu_crit<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqset, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_set_cpu_crit<true>);

} // namespace

