//
// Created by peter on 2026-12-30.
//

//
// Created by peter on 2026-12-28.
//
#include "eval_quantifiers_factory.h"
#include "eval_records.h"

template <bool HasCriterion>
const valms* eval_forall_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    while (!qm.ended()) {
        if constexpr (HasCriterion)
        {
            const valms* crit_val = emf.evalinternal(*qm.criterion, context, threadnumber);
            if (!crit_val || !to_mtbool(*crit_val).v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }
        const valms* rhs = emf.evalinternal(*fc.fcright, context, threadnumber);
        if (rhs && !to_mtbool(*rhs).v.bv) {
            return &FALSE_VALMS;
        }
        qm.multipleadvance();
    }
    return &TRUE_VALMS;
}

template <bool HasCriterion>
const valms* eval_dupeset_cpu(evalmformula& emf,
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
                tot.push_back(v);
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



template <bool HasCriterion>
const valms* eval_setops_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    size_t i = 0;
    setitrsubset* subset = nullptr;

    std::vector<const setitr*> composite {};
    bool first = true;
    valms& res = emf.alloc_valms(mtset);
    while (!qm.ended())
    {

        const valms* crit_val = emf.evalinternal(*qm.criterion, context, threadnumber);
        if (!crit_val || !to_mtbool(*crit_val).v.bv)
        {
            qm.multipleadvance();
            continue;
        }
        const valms* rhs = emf.evalinternal(*fc.fcright, context, threadnumber);
        if (first)
        {
            if (rhs->t == mttuple)
                res.t = mttuple;
            first = false;
        }
        SETITR_ptr converted;
        mtconverttoset(*rhs,converted);
        composite.push_back(std::move(converted));

        qm.multipleadvance();
    }
    std::unique_ptr<abstractops> abstractops;
    if (res.t == mtset)
        abstractops = getsetops(composite);
    else
        abstractops = gettupleops(composite);
    res.seti = abstractops->setops(fc.fo);
    if (!res.seti)
        res.seti = make_setitr<setitrint>(0);
    return &res;
}





namespace {
    const bool reg_quantifiers1 =
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqforall, StorageMode::CPU, FilterMode::None},
            &eval_forall_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqforall, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_forall_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqdupeset, StorageMode::CPU, FilterMode::None},
            &eval_dupeset_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqdupeset, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_dupeset_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqunion, StorageMode::CPU, FilterMode::None},
            &eval_setops_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqunion, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_setops_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
       {formulaoperator::foqintersection, StorageMode::CPU, FilterMode::None},
            &eval_setops_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqintersection, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_setops_cpu<true>) &&

        QuantifierFactory::instance().register_creator(
            {formulaoperator::foqdupeunion, StorageMode::CPU, FilterMode::None},
            &eval_setops_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqdupeunion, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_setops_cpu<true>);



} // namespace

