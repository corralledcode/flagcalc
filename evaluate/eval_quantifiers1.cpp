//
// Created by peter on 2026-12-30.
//

//
// Created by peter on 2026-12-28.
//
#include "eval_quantifiers_factory.h"
#include "eval_records.h"
#include "eval_formulaclass.h"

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

template <bool HasCriterion, bool Extracted>
const valms* eval_setops_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    // size_t i = 0;
    // setitrsubset* subset = nullptr;
    if constexpr (Extracted)
    {
        if (qm.supersetpos.size() > 1)
            std::cerr << "supersetpos.size() > 1 not implemented yet" << std::endl;
        // subset = make_setitr<setitrsubset>(qm.supersetpos[0].parent);
    }

    std::vector<const setitr*> composite {};
    bool first = true;
    valms& res = emf.alloc_valms(threadnumber,mtset);
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            const valms* crit_val = emf.evalinternal(*qm.criterion, context, threadnumber);
            if (!crit_val || !to_mtbool(*crit_val).v.bv)
            {
                qm.multipleadvance();
                // i++;
                continue;
            }
        }
        // if constexpr (Extracted)
        // {
            // subset->set(i);
            // qm.multipleadvance();
            // i++;
            // continue;
        // }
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

template <bool HasCriterion>
const valms* eval_tuple_cpu(evalmformula& emf,
                             const formulaclass& fc,
                             quantifiermanager& qm,
                             namedparams& context,
                             THREADINDEX_t threadnumber)
{
    std::vector<const valms*> tot {};
    while (!qm.ended())
    {
        if constexpr (HasCriterion)
        {
            const valms* c = emf.evalinternal(*qm.criterion, context,threadnumber);
            if (!c->v.bv)
            {
                qm.multipleadvance();
                continue;
            }
        }

        auto v = emf.evalinternal(*fc.fcright, context,threadnumber);
        tot.push_back(v);

        qm.multipleadvance();
    }
    valms& newres = emf.alloc_valms(threadnumber,mttuple);
    idealizeset(tot,newres);

    return &newres;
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
        {formulaoperator::foqunion, StorageMode::CPU, FilterMode::None, SubsetMode::None},
            &eval_setops_cpu<false,false>) &&
        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqunion, StorageMode::CPU, FilterMode::WithCriterion, SubsetMode::None},
            &eval_setops_cpu<true,false>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqunion, StorageMode::CPU, FilterMode::None, SubsetMode::WithSubset},
            &eval_setops_cpu<false,true>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqunion, StorageMode::CPU, FilterMode::WithCriterion, SubsetMode::WithSubset},
            &eval_setops_cpu<true,true>) &&

        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqdupeunion, StorageMode::CPU, FilterMode::None, SubsetMode::None},
            &eval_setops_cpu<false,false>) &&
        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqdupeunion, StorageMode::CPU, FilterMode::WithCriterion, SubsetMode::None},
            &eval_setops_cpu<true,false>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqdupeunion, StorageMode::CPU, FilterMode::None, SubsetMode::WithSubset},
            &eval_setops_cpu<false,true>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqdupeunion, StorageMode::CPU, FilterMode::WithCriterion, SubsetMode::WithSubset},
            &eval_setops_cpu<true,true>) &&

        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqintersection, StorageMode::CPU, FilterMode::None, SubsetMode::None},
            &eval_setops_cpu<false,false>) &&
        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqintersection, StorageMode::CPU, FilterMode::WithCriterion, SubsetMode::None},
            &eval_setops_cpu<true,false>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqintersection, StorageMode::CPU, FilterMode::None, SubsetMode::WithSubset},
            &eval_setops_cpu<false,true>) &&
        QuantifierFactory::instance().register_creator(
                {formulaoperator::foqintersection, StorageMode::CPU, FilterMode::WithCriterion, SubsetMode::WithSubset},
            &eval_setops_cpu<true,true>) &&

        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqtuple, StorageMode::CPU, FilterMode::None},
            &eval_tuple_cpu<false>) &&
        QuantifierFactory::instance().register_creator(
        {formulaoperator::foqtuple, StorageMode::CPU, FilterMode::WithCriterion},
            &eval_tuple_cpu<true>);



} // namespace

