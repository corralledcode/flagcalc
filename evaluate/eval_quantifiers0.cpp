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
        if constexpr (HasCriterion)
        {
            const valms* crit_val = emf.evalinternal(*qm.criterion, context, threadnumber);
            if (!to_mtbool(*crit_val).v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        const valms* rhs = emf.evalinternal(*fc.fcright, context, threadnumber);
        if (rhs && to_mtbool(*rhs).v.bv) {
            return &TRUE_VALMS;
        }

        qm.multipleadvance();
    }
    return &FALSE_VALMS;
}


template <bool HasCriterion, bool Extracted, bool Duplicated>
const valms* eval_set_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    if constexpr (Extracted && !HasCriterion)
    {
        valms& newres = emf.alloc_valms(threadnumber,mtset);
        newres.seti = qm.supersetpos[0].parent->clone();
        return &newres;
    }
    size_t i = 0;
    setitrsubset* subset = nullptr;

    if constexpr (Extracted)
    {
        if (qm.supersetpos.size() > 1)
            std::cerr << "supersetpos.size() > 1 not implemented yet" << std::endl;
        subset = make_setitr<setitrsubset>(qm.supersetpos[0].parent);
    }
    std::vector<const valms*> tot {};
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            const valms* c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                i++;
                qm.multipleadvance();
                continue;
            }
        }
        if constexpr (Extracted)
        {
            subset->set(i);
            i++;
            qm.multipleadvance();
            continue;
        }

        auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
        if constexpr (!Duplicated)
        {
            bool match = false;
            for (VERTEX_t i = 0; !match && i < tot.size(); i++)
                match = match || mtareequal(*tot[i], *v);
            if (!match) {
                tot.push_back(v);
            }
        } else
            tot.push_back(v);

        qm.multipleadvance();
    }
    valms& newres = emf.alloc_valms(threadnumber,mtset);
    if constexpr (!Extracted)
        idealizeset(tot,newres);
    else
    {
        subset->invalidate();
        newres.seti = subset;
    }
    return &newres;
}

namespace {
    const bool reg_quantifiers0 =
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexists, StorageMode::CPU, FilterMode::None},
            &eval_exists_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqexists, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_exists_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqset, StorageMode::CPU, FilterMode::None, SubsetMode::None},
            &eval_set_cpu<false,false,false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqset, StorageMode::CPU, FilterMode::WithCriterion, SubsetMode::None},
            &eval_set_cpu<true,false,false>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqset, StorageMode::CPU, FilterMode::None, SubsetMode::WithSubset},
            &eval_set_cpu<false, true, false>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqset, StorageMode::CPU, FilterMode::WithCriterion, SubsetMode::WithSubset},
            &eval_set_cpu<true, true, false>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqdupeset, StorageMode::CPU, FilterMode::None, SubsetMode::None},
            &eval_set_cpu<false,false,true>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqdupeset, StorageMode::CPU, FilterMode::WithCriterion, SubsetMode::None},
            &eval_set_cpu<true,false,true>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqdupeset, StorageMode::CPU, FilterMode::None, SubsetMode::WithSubset},
            &eval_set_cpu<false, true, true>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqdupeset, StorageMode::CPU, FilterMode::WithCriterion, SubsetMode::WithSubset},
            &eval_set_cpu<true, true, true>);


} // namespace

